"""
Table and net region mapping.

Accumulates table bounding-box detections over multiple frames to compute a
stable region, then defines left/right zones relative to the net (estimated
as the table midpoint).
"""

from typing import List, Optional, Tuple

import numpy as np

from config import settings
from .detector import Detection


class TableRegion:
    """
    Maintains a rolling buffer of table bounding boxes and derives a stable
    region plus net-line from their median.

    Usage::

        region = TableRegion()
        region.update(table_detections)
        side = region.get_side(ball_x)
    """

    def __init__(
        self,
        buffer_size: int = settings.TABLE_BBOX_BUFFER_FRAMES,
        padding: int = settings.TABLE_BBOX_PADDING,
    ):
        self.buffer_size = buffer_size
        self.padding = padding
        self._bbox_buffer: List[Tuple[float, float, float, float]] = []
        self._stable_bbox: Optional[Tuple[float, float, float, float]] = None

    def update(self, table_detections: List[Detection]):
        """
        Add table detections from the current frame to the rolling buffer.
        If multiple tables are detected, the largest (by area) is used.
        """
        if not table_detections:
            return

        # Pick the largest table detection
        best = max(
            table_detections,
            key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]),
        )
        self._bbox_buffer.append(best.bbox)

        # Keep only the most recent entries
        if len(self._bbox_buffer) > self.buffer_size:
            self._bbox_buffer = self._bbox_buffer[-self.buffer_size:]

        # Recompute stable bbox as the median of buffered bboxes
        arr = np.array(self._bbox_buffer, dtype=np.float64)
        med = np.median(arr, axis=0)
        self._stable_bbox = (
            med[0] - self.padding,
            med[1] - self.padding,
            med[2] + self.padding,
            med[3] + self.padding,
        )

    def get_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        """Return the stable (median) table bounding box, or None."""
        return self._stable_bbox

    def get_net_line(self) -> Optional[float]:
        """
        Estimate the net x-coordinate as the horizontal center of the
        stable table bounding box.
        """
        if self._stable_bbox is None:
            return None
        x1, _, x2, _ = self._stable_bbox
        return (x1 + x2) / 2.0

    def get_side(self, x: float) -> Optional[str]:
        """
        Determine which side of the net a given x-coordinate falls on.

        Returns
        -------
        "left", "right", or None if the table region is not yet established.
        """
        net_x = self.get_net_line()
        if net_x is None:
            return None
        return "left" if x < net_x else "right"

    def contains(self, x: float, y: float) -> bool:
        """Check whether the point (x, y) is within the stable table region."""
        if self._stable_bbox is None:
            return False
        x1, y1, x2, y2 = self._stable_bbox
        return x1 <= x <= x2 and y1 <= y <= y2

    def is_ready(self) -> bool:
        """Whether enough frames have been accumulated for a stable bbox."""
        return self._stable_bbox is not None and len(self._bbox_buffer) >= 5
