"""Shared constants, error types and small helpers used across the project."""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SUPPORTED_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
MAX_UPLOAD_MB = 500
DEFAULT_FPS = 30.0

# COCO class ids used by the pretrained YOLO models for road vehicles.
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class TrafficMonitorError(Exception):
    """Base class for errors whose message is safe to show to the user."""


class ModelLoadError(TrafficMonitorError):
    """The detector or tracker could not be created."""


class VideoError(TrafficMonitorError):
    """The video could not be read, written or processed."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int  # 0 when the container does not report it


def validate_confidence(value: float) -> float:
    """Return the threshold as a float, or raise ValueError if it is not in (0, 1)."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not is_number or not 0.0 < value < 1.0:
        raise ValueError("Confidence threshold must be a number between 0 and 1 (exclusive).")
    return float(value)


def validate_video_upload(filename: str, size_bytes: int) -> None:
    """Reject files that are obviously not usable before they are written to disk."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise VideoError(f"Unsupported file type '{extension or filename}'. Supported formats: {supported}.")
    if size_bytes <= 0:
        raise VideoError("The uploaded file is empty.")
    if size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
        raise VideoError(f"The file is larger than the {MAX_UPLOAD_MB} MB limit.")


def _safe_stem(filename: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_")
    return stem or "video"


def save_uploaded_video(data: bytes, filename: str) -> Path:
    """Write uploaded bytes to data/uploads and return the new path."""
    try:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOADS_DIR / f"{int(time.time() * 1000)}_{_safe_stem(filename)}{Path(filename).suffix.lower()}"
        path.write_bytes(data)
    except OSError as exc:
        raise VideoError(f"Could not save the uploaded video: {exc}") from exc
    return path


def make_output_path(source_name: str) -> Path:
    """Build a unique path for the processed video inside outputs/."""
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VideoError(f"Could not create the output folder: {exc}") from exc
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return OUTPUTS_DIR / f"processed_{_safe_stem(source_name)}_{timestamp}.mp4"


def remove_file_quietly(path: Path | None) -> None:
    """Delete a file if it exists; log (rather than raise) if that fails."""
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not delete %s: %s", path, exc)


def open_video(path: Path) -> cv2.VideoCapture:
    """Open a video with OpenCV or raise a readable VideoError."""
    if not Path(path).is_file():
        raise VideoError(f"Video file not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoError(
            "OpenCV could not open this video. The file may be corrupted or use a codec "
            "this OpenCV build cannot decode. Try re-encoding it as H.264 MP4."
        )
    return capture


def read_video_info(path: Path) -> VideoInfo:
    """Read basic metadata and confirm that at least one frame can be decoded."""
    capture = open_video(path)
    try:
        ok, first_frame = capture.read()
        if not ok or first_frame is None:
            raise VideoError("The video contains no readable frames.")
        height, width = first_frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            logger.warning("Video reports no valid FPS; assuming %.0f.", DEFAULT_FPS)
            fps = DEFAULT_FPS
        frame_count = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
    finally:
        capture.release()
    return VideoInfo(width=width, height=height, fps=float(fps), frame_count=frame_count)


def read_first_frame(path: Path) -> np.ndarray:
    """Return the first frame (BGR) of a video, for previews."""
    capture = open_video(path)
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise VideoError("The video contains no readable frames.")
    return frame


def scaled_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    """Shrink to max_width keeping the aspect ratio; max_width=0 keeps the original size.

    Both sides are rounded down to even numbers because H.264 (yuv420p) needs that.
    """
    if max_width and width > max_width:
        height = round(height * max_width / width)
        width = max_width
    return max(width - width % 2, 2), max(height - height % 2, 2)
