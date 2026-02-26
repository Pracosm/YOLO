"""
Object detector using YOLOv8 (ultralytics).

Wraps YOLO inference in a clean interface that returns structured `Detection`
objects filtered to our target classes.
"""

from typing import NamedTuple, List

import numpy as np
from ultralytics import YOLO

from config import settings


class Detection(NamedTuple):
    """A single detected object in one frame."""
    class_name: str
    bbox: tuple  # (x1, y1, x2, y2) — top-left + bottom-right in pixels
    confidence: float
    center: tuple  # (cx, cy) — center point of the bbox


class ObjectDetector:
    """
    Loads a YOLOv8 model and runs inference on individual frames.

    Usage::

        detector = ObjectDetector()
        detections = detector.detect(frame)
    """

    def __init__(
        self,
        model_path: str = settings.YOLO_MODEL_PATH,
        conf_threshold: float = settings.CONFIDENCE_THRESHOLD,
        target_classes: list = None,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_classes = target_classes or settings.TARGET_CLASS_NAMES

        # Build a mapping from class index → name for the loaded model
        self._class_names: dict = self.model.names  # {0: 'person', 1: 'bicycle', ...}

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run YOLO inference on a single BGR frame.

        Returns
        -------
        list[Detection]
            Filtered detections that match the target classes and exceed the
            confidence threshold.
        """
        results = self.model(frame, conf=self.conf_threshold, verbose=False)

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                class_name = self._class_names.get(cls_id, "unknown")
                confidence = float(boxes.conf[i].item())

                if class_name not in self.target_classes:
                    continue

                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                detections.append(
                    Detection(
                        class_name=class_name,
                        bbox=(x1, y1, x2, y2),
                        confidence=confidence,
                        center=(cx, cy),
                    )
                )

        return detections

    def detect_balls(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections to only ball-class objects."""
        return [d for d in detections if d.class_name in settings.BALL_CLASS_NAMES]

    def detect_tables(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections to only table-class objects."""
        return [d for d in detections if d.class_name in settings.TABLE_CLASS_NAMES]

    def detect_players(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections to only player-class objects."""
        return [d for d in detections if d.class_name in settings.PLAYER_CLASS_NAMES]
