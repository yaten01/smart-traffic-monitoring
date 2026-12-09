"""Vehicle detection with a pretrained Ultralytics YOLO model."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.utils import MODELS_DIR, VEHICLE_CLASSES, ModelLoadError, validate_confidence

logger = logging.getLogger(__name__)

AVAILABLE_MODELS = ("yolov8n.pt", "yolov8s.pt")


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int


class VehicleDetector:
    """Wraps a COCO-pretrained YOLO model and keeps only vehicle classes."""

    def __init__(self, weights_name: str = "yolov8n.pt", image_size: int = 640) -> None:
        self.weights_name = weights_name
        self.image_size = image_size
        self._model = self._load_model(weights_name)

    @staticmethod
    def _load_model(weights_name: str):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError(
                "The 'ultralytics' package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        weights_path = MODELS_DIR / weights_name
        try:
            # Ultralytics downloads official weights to this path if the file is missing.
            return YOLO(str(weights_path))
        except Exception as exc:
            logger.exception("Failed to load YOLO weights from %s", weights_path)
            if weights_path.exists():
                reason = "The weights file exists but could not be loaded (it may be corrupted)."
            else:
                reason = (
                    "The weights file is missing and the automatic download failed. "
                    "Check your internet connection or download it manually."
                )
            raise ModelLoadError(
                f"Could not load '{weights_name}'. {reason} "
                f"Expected location: {weights_path}. See SETUP.md, step 5."
            ) from exc

    def detect(
        self,
        frame: np.ndarray,
        confidence: float,
        class_ids: Iterable[int] = tuple(VEHICLE_CLASSES),
    ) -> list[Detection]:
        """Run the model on one BGR frame and return vehicle detections only."""
        confidence = validate_confidence(confidence)
        wanted = sorted(set(class_ids))
        unknown = [class_id for class_id in wanted if class_id not in VEHICLE_CLASSES]
        if not wanted or unknown:
            raise ValueError(f"class_ids must be a non-empty subset of {sorted(VEHICLE_CLASSES)}.")

        results = self._model.predict(
            frame, conf=confidence, imgsz=self.image_size, classes=wanted, verbose=False
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        coordinates = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        labels = boxes.cls.cpu().numpy().astype(int)
        return [
            Detection(tuple(float(v) for v in xyxy), float(score), int(label))
            for xyxy, score, label in zip(coordinates, scores, labels)
        ]
