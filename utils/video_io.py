"""
Video I/O helpers: reading frames, writing annotated output, and drawing
detection overlays, trajectory trails, and zone highlights.
"""

from typing import List, Optional, Tuple, Generator

import cv2
import numpy as np

from config import settings
from .detector import Detection
from .tracker import TrackPoint


class VideoReader:
    """
    Thin wrapper around cv2.VideoCapture.

    Yields ``(frame_id, frame)`` tuples and exposes video metadata.
    """

    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")

    @property
    def fps(self) -> float:
        return self.cap.get(cv2.CAP_PROP_FPS)

    @property
    def width(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def total_frames(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def frames(self) -> Generator[Tuple[int, np.ndarray], None, None]:
        """Yield ``(frame_id, frame)`` for every frame in the video."""
        frame_id = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame_id, frame
            frame_id += 1

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()


class VideoWriter:
    """Thin wrapper around cv2.VideoWriter with codec selection."""

    def __init__(self, path: str, fps: float, width: int, height: int,
                 codec: str = settings.OUTPUT_CODEC):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise IOError(f"Cannot open video writer: {path}")

    def write(self, frame: np.ndarray):
        self.writer.write(frame)

    def release(self):
        self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()


# ─── Drawing Utilities ────────────────────────────────────────────────────────

def _get_color(class_name: str) -> Tuple[int, int, int]:
    """Map a class name to its annotation color."""
    if class_name in settings.BALL_CLASS_NAMES:
        return settings.ANNOTATION_COLORS["ball"]
    if class_name in settings.TABLE_CLASS_NAMES:
        return settings.ANNOTATION_COLORS["table"]
    if class_name in settings.NET_CLASS_NAMES:
        return settings.ANNOTATION_COLORS["net"]
    if class_name in settings.PLAYER_CLASS_NAMES:
        return settings.ANNOTATION_COLORS["player"]
    return (200, 200, 200)


def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw bounding boxes with class labels on the frame."""
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        color = _get_color(det.class_name)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, settings.ANNOTATION_THICKNESS)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, settings.ANNOTATION_FONT_SCALE, 1
        )
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(
            frame, label, (x1, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, settings.ANNOTATION_FONT_SCALE,
            (0, 0, 0), 1, cv2.LINE_AA,
        )
    return frame


def draw_trajectory(
    frame: np.ndarray, trail: List[TrackPoint]
) -> np.ndarray:
    """Draw the ball trajectory trail with fading opacity."""
    if len(trail) < 2:
        return frame
    color = settings.ANNOTATION_COLORS["trajectory"]
    n = len(trail)
    for i in range(1, n):
        alpha = i / n  # 0 → oldest, 1 → newest
        pt1 = (int(trail[i - 1].x), int(trail[i - 1].y))
        pt2 = (int(trail[i].x), int(trail[i].y))
        thickness = max(1, int(alpha * 3))
        faded = tuple(int(c * alpha) for c in color)
        cv2.line(frame, pt1, pt2, faded, thickness, cv2.LINE_AA)

    # Draw a solid circle at the last point
    last = trail[-1]
    cv2.circle(frame, (int(last.x), int(last.y)), 5, color, -1, cv2.LINE_AA)
    return frame


def draw_zones(
    frame: np.ndarray,
    table_bbox: Optional[Tuple[float, float, float, float]],
    net_x: Optional[float],
) -> np.ndarray:
    """Draw semi-transparent left/right zone overlays on the table area."""
    if table_bbox is None or net_x is None:
        return frame

    overlay = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in table_bbox]
    nx = int(net_x)

    # Left zone
    cv2.rectangle(overlay, (x1, y1), (nx, y2),
                  settings.ANNOTATION_COLORS["zone_left"], -1)
    # Right zone
    cv2.rectangle(overlay, (nx, y1), (x2, y2),
                  settings.ANNOTATION_COLORS["zone_right"], -1)

    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

    # Net line
    cv2.line(frame, (nx, y1), (nx, y2),
             settings.ANNOTATION_COLORS["net"], 2, cv2.LINE_AA)

    return frame


def draw_annotations(
    frame: np.ndarray,
    detections: List[Detection],
    trail: List[TrackPoint],
    table_bbox: Optional[Tuple[float, float, float, float]] = None,
    net_x: Optional[float] = None,
) -> np.ndarray:
    """
    Master annotation function — composes all overlays onto the frame.
    Order matters: zones (bottom) → detections → trajectory (top).
    """
    frame = draw_zones(frame, table_bbox, net_x)
    frame = draw_detections(frame, detections)
    frame = draw_trajectory(frame, trail)
    return frame
