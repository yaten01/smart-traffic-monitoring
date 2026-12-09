"""Video pipeline: read frames, detect, track, count, annotate and write the result."""

from __future__ import annotations

import logging
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, Sequence

import cv2
import numpy as np

from src.analytics import FrameSample
from src.congestion import (
    CongestionThresholds,
    RoadRegion,
    average_readings,
    classify_congestion,
    measure_density,
)
from src.detector import Detection
from src.tracker import Track, VehicleTracker
from src.utils import (
    VEHICLE_CLASSES,
    VideoError,
    VideoInfo,
    open_video,
    read_video_info,
    remove_file_quietly,
    scaled_size,
    validate_confidence,
)
from src.vehicle_counter import CountingLine, CrossingEvent, VehicleCounter

logger = logging.getLogger(__name__)

PROGRESS_EVERY_N_FRAMES = 10

ACCENT_BGR = (107, 111, 42)  # muted teal, same as the UI accent colour
CLASS_COLORS_BGR = {
    "car": (107, 111, 42),
    "motorcycle": (31, 121, 183),
    "bus": (106, 84, 68),
    "truck": (62, 62, 162),
}

# progress_callback(frames_done, total_frames (0 if unknown), current_fps, preview_frame)
ProgressCallback = Callable[[int, int, float, np.ndarray], None]


class FrameDetector(Protocol):
    def detect(self, frame: np.ndarray, confidence: float, class_ids: Sequence[int]) -> list[Detection]: ...


class ObjectTracker(Protocol):
    def update(self, detections: Sequence[Detection], frame: np.ndarray | None = None) -> list[Track]: ...


@dataclass
class ProcessingSettings:
    confidence: float = 0.35
    class_ids: tuple[int, ...] = tuple(VEHICLE_CLASSES)
    max_width: int = 960  # frames wider than this are scaled down; 0 keeps the original size
    max_seconds: float = 0.0  # 0 processes the whole video
    line_position: float = 0.6  # counting line height as a fraction of the frame
    direction: str = "both"
    region_top: float = 0.4  # road region starts here, as a fraction of the frame height
    smoothing_seconds: float = 2.0
    thresholds: CongestionThresholds = field(default_factory=CongestionThresholds)


@dataclass
class ProcessingResult:
    output_path: Path
    browser_compatible: bool
    source_info: VideoInfo
    output_size: tuple[int, int]
    processed_frames: int
    duration_s: float
    elapsed_s: float
    average_fps: float
    class_names: list[str]
    counts: dict[str, int]
    events: list[CrossingEvent]
    samples: list[FrameSample]
    notes: list[str]


def validate_settings(settings: ProcessingSettings) -> None:
    validate_confidence(settings.confidence)
    if not settings.class_ids or any(c not in VEHICLE_CLASSES for c in settings.class_ids):
        raise ValueError(f"class_ids must be a non-empty subset of {sorted(VEHICLE_CLASSES)}.")
    if settings.max_width < 0 or settings.max_seconds < 0:
        raise ValueError("max_width and max_seconds cannot be negative.")
    if settings.smoothing_seconds <= 0:
        raise ValueError("smoothing_seconds must be positive.")


def build_geometry(width: int, height: int, settings: ProcessingSettings) -> tuple[CountingLine, RoadRegion]:
    """Counting line and road region for a frame of the given (already scaled) size."""
    line = CountingLine.horizontal(width, height, settings.line_position)
    region = RoadRegion.from_top_fraction(width, height, settings.region_top)
    return line, region


# --- drawing -----------------------------------------------------------------------------


def _put_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int], scale: float) -> None:
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = origin
    y = max(y, text_h + baseline + 2)
    cv2.rectangle(frame, (x, y - text_h - baseline - 2), (x + text_w + 4, y + 2), color, -1)
    cv2.putText(frame, text, (x + 2, y - baseline), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_guides(frame: np.ndarray, line: CountingLine, region: RoadRegion) -> None:
    """Draw the road region outline and the counting line (in place)."""
    cv2.rectangle(frame, (int(region.x1), int(region.y1)), (int(region.x2) - 1, int(region.y2) - 1), (150, 150, 150), 1)
    cv2.line(frame, tuple(map(int, line.start)), tuple(map(int, line.end)), ACCENT_BGR, 2)


def draw_annotations(
    frame: np.ndarray,
    tracks: Sequence[Track],
    line: CountingLine,
    region: RoadRegion,
    counter: VehicleCounter,
    congestion_level: str,
) -> None:
    """Draw boxes, IDs, the counting line and a small counter overlay (in place)."""
    scale = max(0.4, frame.shape[1] / 1600)
    draw_guides(frame, line, region)

    for track in tracks:
        name = VEHICLE_CLASSES.get(track.class_id, "vehicle")
        color = CLASS_COLORS_BGR.get(name, ACCENT_BGR)
        x1, y1, x2, y2 = (int(v) for v in track.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        _put_label(frame, f"{name} #{track.track_id} {track.confidence:.2f}", (x1, y1), color, scale)

    lines = [f"Counted: {counter.total}", f"Congestion: {congestion_level}"]
    lines += [f"{name}: {count}" for name, count in counter.counts.items()]
    for row, text in enumerate(lines):
        _put_label(frame, text, (8, int(22 * scale * 1.6 * (row + 1))), (60, 60, 60), scale)


# --- pipeline ----------------------------------------------------------------------------


class _Pipeline:
    """Holds the per-video state needed to process frames one at a time."""

    def __init__(
        self,
        detector: FrameDetector,
        tracker: ObjectTracker,
        settings: ProcessingSettings,
        size: tuple[int, int],
        fps: float,
        class_names: list[str],
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.settings = settings
        self.fps = fps
        self.line, self.region = build_geometry(size[0], size[1], settings)
        self.counter = VehicleCounter(self.line, class_names, settings.direction)
        self.recent = deque(maxlen=max(1, round(settings.smoothing_seconds * fps)))
        self.events: list[CrossingEvent] = []
        self.samples: list[FrameSample] = []

    def process(self, frame: np.ndarray, frame_index: int) -> None:
        """Run all analysis on a frame and draw the results onto it."""
        detections = self.detector.detect(frame, self.settings.confidence, self.settings.class_ids)
        tracks = self.tracker.update(detections, frame)
        self.events.extend(self.counter.update(tracks, frame_index))

        self.recent.append(measure_density([t.box for t in tracks], self.region))
        smoothed = average_readings(self.recent)
        level = classify_congestion(smoothed, self.settings.thresholds)
        self.samples.append(
            FrameSample(frame_index, frame_index / self.fps, smoothed.vehicles_in_region, smoothed.occupancy, level)
        )
        draw_annotations(frame, tracks, self.line, self.region, self.counter, level)


def _run_frames(
    capture: cv2.VideoCapture,
    writer: cv2.VideoWriter,
    pipeline: _Pipeline,
    size: tuple[int, int],
    max_frames: int | None,
    total_frames: int,
    progress_callback: ProgressCallback | None,
) -> tuple[int, float]:
    """Process frames sequentially. Returns (frames processed, elapsed seconds)."""
    frames_done = 0
    started = time.perf_counter()
    while max_frames is None or frames_done < max_frames:
        ok, frame = capture.read()
        if not ok or frame is None:
            break  # end of video, or a decoding failure we cannot recover from
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

        pipeline.process(frame, frames_done)
        writer.write(frame)
        frames_done += 1

        if progress_callback and frames_done % PROGRESS_EVERY_N_FRAMES == 0:
            elapsed = max(time.perf_counter() - started, 1e-9)
            progress_callback(frames_done, total_frames, frames_done / elapsed, frame)
    return frames_done, max(time.perf_counter() - started, 1e-9)


def _transcode_for_browser(source: Path, target: Path) -> bool:
    """Re-encode to H.264 so browsers can play the file. Returns False if that failed."""
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # missing package or missing binary
        logger.warning("ffmpeg is not available (%s); keeping the OpenCV-encoded file.", exc)
        return False

    command = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(target),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        logger.warning("ffmpeg transcoding failed: %s", getattr(exc, "stderr", exc))
        return False
    return True


def process_video(
    input_path: Path,
    output_path: Path,
    detector: FrameDetector,
    settings: ProcessingSettings,
    tracker: ObjectTracker | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ProcessingResult:
    """Detect, track and count vehicles in a video and write an annotated copy."""
    validate_settings(settings)
    info = read_video_info(input_path)
    size = scaled_size(info.width, info.height, settings.max_width)
    class_names = [VEHICLE_CLASSES[class_id] for class_id in settings.class_ids]
    pipeline = _Pipeline(detector, tracker or VehicleTracker(frame_rate=info.fps), settings, size, info.fps, class_names)

    max_frames = int(settings.max_seconds * info.fps) if settings.max_seconds > 0 else None
    total_frames = min(info.frame_count, max_frames) if max_frames and info.frame_count else (max_frames or info.frame_count)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_path.with_name(f"{output_path.stem}_raw.mp4")

    capture = open_video(input_path)
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, size)
    try:
        if not writer.isOpened():
            raise VideoError(f"Could not create the output video at {raw_path}. Check disk space and folder permissions.")
        frames_done, elapsed = _run_frames(capture, writer, pipeline, size, max_frames, total_frames, progress_callback)
    except BaseException as exc:
        # Includes user interruption: do not leave partial files behind.
        capture.release()
        writer.release()
        remove_file_quietly(raw_path)
        remove_file_quietly(output_path)
        if isinstance(exc, MemoryError):
            raise VideoError(
                "Ran out of memory while processing. Try a smaller frame width, a smaller model or a shorter clip."
            ) from exc
        raise
    finally:
        capture.release()
        writer.release()

    if frames_done == 0:
        remove_file_quietly(raw_path)
        raise VideoError("No frames could be decoded from the video.")

    notes: list[str] = []
    if max_frames is None and info.frame_count and frames_done < 0.98 * info.frame_count:
        notes.append(
            f"The video stopped decoding at frame {frames_done} of {info.frame_count}; "
            "the rest of the file may be damaged."
        )

    browser_compatible = _transcode_for_browser(raw_path, output_path)
    if browser_compatible:
        remove_file_quietly(raw_path)
    else:
        raw_path.replace(output_path)
        notes.append(
            "The video could not be re-encoded to H.264, so it may not play inside the browser. "
            "Download it and open it with a desktop player."
        )

    return ProcessingResult(
        output_path=output_path,
        browser_compatible=browser_compatible,
        source_info=info,
        output_size=size,
        processed_frames=frames_done,
        duration_s=frames_done / info.fps,
        elapsed_s=elapsed,
        average_fps=frames_done / elapsed,
        class_names=class_names,
        counts=pipeline.counter.counts,
        events=pipeline.events,
        samples=pipeline.samples,
        notes=notes,
    )
