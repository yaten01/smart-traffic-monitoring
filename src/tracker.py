"""Multi-object tracking with ByteTrack (the implementation shipped in Ultralytics)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence

import numpy as np

from src.detector import Detection
from src.utils import ModelLoadError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Track:
    track_id: int
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


class _DetectionBatch:
    """The few arrays that Ultralytics' BYTETracker reads from a batch of detections."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh  # centre x, centre y, width, height
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)


class VehicleTracker:
    """Assigns persistent IDs to detections using ByteTrack.

    A track that disappears (for example behind another vehicle) is kept alive
    for `lost_seconds` so it can recover its ID when it reappears.
    """

    def __init__(
        self,
        frame_rate: float = 30.0,
        lost_seconds: float = 1.0,
        match_threshold: float = 0.8,
        track_threshold: float = 0.25,
    ) -> None:
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
        except ImportError as exc:
            raise ModelLoadError(
                "The 'ultralytics' package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        args = SimpleNamespace(
            track_high_thresh=track_threshold,
            track_low_thresh=0.1,
            new_track_thresh=track_threshold,
            # BYTETracker scales this by frame_rate / 30, so 30 * seconds gives a time limit in seconds.
            track_buffer=max(1, int(round(30 * lost_seconds))),
            match_thresh=match_threshold,
            fuse_score=True,
        )
        # Track IDs come from a global counter; reset it so every video starts at 1.
        if hasattr(BYTETracker, "reset_id"):
            BYTETracker.reset_id()
        self._tracker = BYTETracker(args, frame_rate=max(1, int(round(frame_rate))))

    def update(self, detections: Sequence[Detection], frame: np.ndarray | None = None) -> list[Track]:
        """Feed one frame of detections and return the currently active tracks."""
        batch = self._to_batch(detections)
        rows = self._tracker.update(batch, frame)
        # Each row: x1, y1, x2, y2, track_id, confidence, class_id, detection_index
        return [
            Track(
                track_id=int(row[4]),
                box=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                confidence=float(row[5]),
                class_id=int(row[6]),
            )
            for row in rows
        ]

    @staticmethod
    def _to_batch(detections: Sequence[Detection]) -> _DetectionBatch:
        if not detections:
            return _DetectionBatch(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
            )
        xyxy = np.array([d.box for d in detections], dtype=np.float32)
        xywh = np.empty_like(xyxy)
        xywh[:, 0] = (xyxy[:, 0] + xyxy[:, 2]) / 2
        xywh[:, 1] = (xyxy[:, 1] + xyxy[:, 3]) / 2
        xywh[:, 2] = xyxy[:, 2] - xyxy[:, 0]
        xywh[:, 3] = xyxy[:, 3] - xyxy[:, 1]
        conf = np.array([d.confidence for d in detections], dtype=np.float32)
        cls = np.array([d.class_id for d in detections], dtype=np.float32)
        return _DetectionBatch(xywh, conf, cls)
