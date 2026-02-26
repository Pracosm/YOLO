"""
Unit tests for utils.detector.ObjectDetector.

Uses mocked YOLO model to test filtering, class mapping, and Detection
named-tuple construction.
"""

import sys
import os
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.detector import ObjectDetector, Detection
from config import settings


class MockBox:
    """Simulates a single YOLO result box."""

    def __init__(self, cls_id, conf, xyxy):
        self.cls = [MagicMock(item=MagicMock(return_value=cls_id))]
        self.conf = [MagicMock(item=MagicMock(return_value=conf))]
        self.xyxy = [MagicMock(tolist=MagicMock(return_value=xyxy))]

    def __len__(self):
        return 1


class MockBoxes:
    """Simulates the boxes attribute of a YOLO result with multiple detections."""

    def __init__(self, items):
        self._items = items
        # Build flat arrays so indexing works
        self.cls = [MagicMock(item=MagicMock(return_value=it[0])) for it in items]
        self.conf = [MagicMock(item=MagicMock(return_value=it[1])) for it in items]
        self.xyxy = [MagicMock(tolist=MagicMock(return_value=it[2])) for it in items]

    def __len__(self):
        return len(self._items)


class MockResult:
    """Simulates a single ultralytics result."""

    def __init__(self, boxes):
        self.boxes = boxes


@pytest.fixture
def mock_detector():
    """Create an ObjectDetector with a mocked YOLO model."""
    with patch("utils.detector.YOLO") as MockYOLO:
        mock_model = MagicMock()
        # COCO class names subset
        mock_model.names = {
            0: "person",
            32: "sports ball",
            60: "dining table",
        }
        MockYOLO.return_value = mock_model
        detector = ObjectDetector(model_path="fake.pt", conf_threshold=0.3)
        yield detector, mock_model


def test_detect_returns_detections(mock_detector):
    """Basic detection: model returns results, we get Detection objects."""
    detector, mock_model = mock_detector

    boxes = MockBoxes([
        (32, 0.85, [100.0, 200.0, 120.0, 220.0]),  # sports ball
        (0, 0.70, [300.0, 100.0, 400.0, 300.0]),    # person
    ])
    mock_model.return_value = [MockResult(boxes)]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert len(detections) == 2
    assert detections[0].class_name == "sports ball"
    assert detections[0].confidence == 0.85
    assert detections[0].center == (110.0, 210.0)


def test_detect_filters_unknown_classes(mock_detector):
    """Detections with classes not in target list are filtered out."""
    detector, mock_model = mock_detector

    boxes = MockBoxes([
        (1, 0.90, [10.0, 10.0, 50.0, 50.0]),  # "bicycle" — not a target
    ])
    # Add bicycle to model names
    mock_model.names[1] = "bicycle"
    mock_model.return_value = [MockResult(boxes)]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert len(detections) == 0


def test_detect_balls_filter(mock_detector):
    """detect_balls() returns only ball-class detections."""
    detector, _ = mock_detector

    mixed = [
        Detection("sports ball", (10, 10, 20, 20), 0.9, (15, 15)),
        Detection("person", (100, 100, 200, 200), 0.8, (150, 150)),
        Detection("dining table", (0, 0, 640, 480), 0.7, (320, 240)),
    ]
    balls = detector.detect_balls(mixed)
    assert len(balls) == 1
    assert balls[0].class_name == "sports ball"


def test_detect_tables_filter(mock_detector):
    """detect_tables() returns only table-class detections."""
    detector, _ = mock_detector

    mixed = [
        Detection("sports ball", (10, 10, 20, 20), 0.9, (15, 15)),
        Detection("dining table", (0, 0, 640, 480), 0.7, (320, 240)),
    ]
    tables = detector.detect_tables(mixed)
    assert len(tables) == 1
    assert tables[0].class_name == "dining table"


def test_detect_no_results(mock_detector):
    """If YOLO returns no results, detect() returns an empty list."""
    detector, mock_model = mock_detector

    mock_result = MockResult(boxes=None)
    mock_model.return_value = [mock_result]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert detections == []
