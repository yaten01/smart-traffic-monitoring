"""End-to-end test of the video pipeline using a synthetic video.

The real YOLO model and ByteTrack are replaced by a tiny blob detector and a
nearest-centroid tracker, so this test exercises reading, resizing, counting,
drawing, writing and statistics without needing Ultralytics or any download.
"""

import cv2
import numpy as np
import pytest

from src import analytics
from src.detector import Detection
from src.tracker import Track
from src.utils import VideoError
from src.video_processor import ProcessingSettings, process_video

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 20, 60


class BlobDetector:
    """Treats every bright rectangle as a car."""

    def detect(self, frame, confidence, class_ids):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h > 100:
                detections.append(Detection((x, y, x + w, y + h), 0.9, 2))
        return detections


class CentroidTracker:
    """Gives a detection the ID of the nearest track from the previous frame."""

    def __init__(self):
        self._previous: dict[int, tuple[float, float]] = {}
        self._next_id = 1

    def update(self, detections, frame=None):
        current: dict[int, tuple[float, float]] = {}
        tracks = []
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            nearest = min(
                (i for i in self._previous if i not in current),
                key=lambda i: np.hypot(center[0] - self._previous[i][0], center[1] - self._previous[i][1]),
                default=None,
            )
            if nearest is not None and np.hypot(*(np.subtract(center, self._previous[nearest]))) < 40:
                track_id = nearest
            else:
                track_id, self._next_id = self._next_id, self._next_id + 1
            current[track_id] = center
            tracks.append(Track(track_id, detection.box, detection.confidence, detection.class_id))
        self._previous = current
        return tracks


@pytest.fixture
def synthetic_video(tmp_path):
    """Two white 'cars' drive down the frame at different times and x positions."""
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened(), "OpenCV could not create the test video"
    for index in range(FRAMES):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        cv2.rectangle(frame, (60, index * 4 - 20), (90, index * 4 + 10), (255, 255, 255), -1)
        if index >= 20:
            cv2.rectangle(frame, (200, (index - 20) * 4 - 20), (230, (index - 20) * 4 + 10), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def run(synthetic_video, tmp_path, **setting_overrides):
    settings = ProcessingSettings(max_width=0, line_position=0.5, **setting_overrides)
    return process_video(
        synthetic_video, tmp_path / "out" / "result.mp4", BlobDetector(), settings, tracker=CentroidTracker()
    )


def test_pipeline_counts_each_vehicle_once(synthetic_video, tmp_path):
    result = run(synthetic_video, tmp_path)
    assert result.processed_frames == FRAMES
    assert result.counts["car"] == 2
    assert len(result.events) == 2
    assert all(event.direction == "down" for event in result.events)
    assert result.average_fps > 0


def test_pipeline_writes_a_readable_output_video(synthetic_video, tmp_path):
    result = run(synthetic_video, tmp_path)
    assert result.output_path.exists()
    capture = cv2.VideoCapture(str(result.output_path))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    assert ok and frame.shape[:2] == (HEIGHT, WIDTH)
    assert not list(result.output_path.parent.glob("*_raw.mp4")), "temporary file was not cleaned up"


def test_upward_only_direction_counts_nothing_for_downward_traffic(synthetic_video, tmp_path):
    assert run(synthetic_video, tmp_path, direction="up").counts["car"] == 0


def test_max_seconds_limits_processing(synthetic_video, tmp_path):
    result = run(synthetic_video, tmp_path, max_seconds=1.0)
    assert result.processed_frames == FPS


def test_frames_are_scaled_down_keeping_aspect_ratio(synthetic_video, tmp_path):
    settings = ProcessingSettings(max_width=160, line_position=0.5)
    result = process_video(
        synthetic_video, tmp_path / "small.mp4", BlobDetector(), settings, tracker=CentroidTracker()
    )
    assert result.output_size == (160, 120)


def test_progress_callback_receives_updates(synthetic_video, tmp_path):
    updates = []
    settings = ProcessingSettings(max_width=0, line_position=0.5)
    process_video(
        synthetic_video, tmp_path / "p.mp4", BlobDetector(), settings, tracker=CentroidTracker(),
        progress_callback=lambda done, total, fps, frame: updates.append((done, total)),
    )
    assert updates and updates[-1][0] == FRAMES
    assert all(total == FRAMES for _, total in updates)


def test_statistics_come_from_the_processed_video(synthetic_video, tmp_path):
    result = run(synthetic_video, tmp_path)
    events_df = analytics.events_to_dataframe(result.events, result.source_info.fps)
    samples_df = analytics.samples_to_dataframe(result.samples)
    report = analytics.build_interval_report(events_df, samples_df, result.duration_s, 1.0, result.class_names)
    assert report["total_count"].sum() == 2
    assert len(samples_df) == FRAMES


def test_invalid_settings_are_rejected_before_processing(synthetic_video, tmp_path):
    with pytest.raises(ValueError):
        process_video(synthetic_video, tmp_path / "x.mp4", BlobDetector(), ProcessingSettings(confidence=1.5))
    with pytest.raises(ValueError):
        process_video(synthetic_video, tmp_path / "x.mp4", BlobDetector(), ProcessingSettings(class_ids=()))


def test_unreadable_video_raises_video_error_and_leaves_no_files(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        process_video(broken, tmp_path / "out.mp4", BlobDetector(), ProcessingSettings(), tracker=CentroidTracker())
    assert not (tmp_path / "out.mp4").exists()


def test_failure_in_the_detector_cleans_up_partial_output(synthetic_video, tmp_path):
    class FailingDetector:
        def detect(self, frame, confidence, class_ids):
            raise RuntimeError("model crashed")

    output = tmp_path / "failed.mp4"
    with pytest.raises(RuntimeError):
        process_video(synthetic_video, output, FailingDetector(), ProcessingSettings(), tracker=CentroidTracker())
    assert not output.exists()
    assert not list(tmp_path.glob("*_raw.mp4"))
