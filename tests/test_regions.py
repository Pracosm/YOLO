"""
Unit tests for utils.regions.TableRegion.

Tests stable bbox computation, net line estimation, side detection,
and containment checks.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.regions import TableRegion
from utils.detector import Detection


def _make_table_det(x1, y1, x2, y2, conf=0.8):
    """Helper to create a table Detection."""
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return Detection(
        class_name="dining table",
        bbox=(x1, y1, x2, y2),
        confidence=conf,
        center=(cx, cy),
    )


class TestTableRegion:
    """Tests for TableRegion."""

    def test_no_detections(self):
        """Before any detections, region is not ready."""
        region = TableRegion()
        assert not region.is_ready()
        assert region.get_bbox() is None
        assert region.get_net_line() is None
        assert region.get_side(100) is None
        assert not region.contains(100, 100)

    def test_single_detection(self):
        """A single detection sets the bbox (not yet 'ready' but bbox exists)."""
        region = TableRegion(padding=0)
        region.update([_make_table_det(50, 100, 550, 400)])

        bbox = region.get_bbox()
        assert bbox is not None
        assert abs(bbox[0] - 50) < 1
        assert abs(bbox[2] - 550) < 1

    def test_stable_bbox_from_multiple_detections(self):
        """Multiple detections produce a stable median bbox."""
        region = TableRegion(buffer_size=10, padding=0)

        # Feed slightly varying table bboxes
        for i in range(10):
            jitter = i % 3 - 1  # -1, 0, 1
            region.update([_make_table_det(
                50 + jitter, 100 + jitter,
                550 + jitter, 400 + jitter
            )])

        bbox = region.get_bbox()
        assert bbox is not None
        # Median should be very close to (50, 100, 550, 400)
        assert abs(bbox[0] - 50) < 2
        assert abs(bbox[1] - 100) < 2
        assert abs(bbox[2] - 550) < 2
        assert abs(bbox[3] - 400) < 2

    def test_net_line(self):
        """Net line should be the horizontal center of the table bbox."""
        region = TableRegion(padding=0)
        region.update([_make_table_det(100, 50, 500, 350)])

        net_x = region.get_net_line()
        assert net_x is not None
        assert abs(net_x - 300.0) < 1  # (100 + 500) / 2

    def test_get_side_left(self):
        """Points to the left of the net should return 'left'."""
        region = TableRegion(padding=0)
        region.update([_make_table_det(100, 50, 500, 350)])

        assert region.get_side(150) == "left"

    def test_get_side_right(self):
        """Points to the right of the net should return 'right'."""
        region = TableRegion(padding=0)
        region.update([_make_table_det(100, 50, 500, 350)])

        assert region.get_side(450) == "right"

    def test_contains_true(self):
        """Point inside the table bbox returns True."""
        region = TableRegion(padding=0)
        region.update([_make_table_det(100, 100, 400, 300)])

        assert region.contains(250, 200)

    def test_contains_false(self):
        """Point outside the table bbox returns False."""
        region = TableRegion(padding=0)
        region.update([_make_table_det(100, 100, 400, 300)])

        assert not region.contains(50, 50)
        assert not region.contains(500, 500)

    def test_picks_largest_table(self):
        """When multiple tables are detected, the largest by area is used."""
        region = TableRegion(padding=0)

        small = _make_table_det(200, 200, 250, 250)  # 50x50 = 2500
        large = _make_table_det(100, 100, 500, 400)  # 400x300 = 120000

        region.update([small, large])

        bbox = region.get_bbox()
        # Should use the large table
        assert abs(bbox[0] - 100) < 1
        assert abs(bbox[2] - 500) < 1

    def test_buffer_rolling_window(self):
        """Buffer only keeps the last N detections."""
        region = TableRegion(buffer_size=3, padding=0)

        # First 3 detections at position A
        for _ in range(3):
            region.update([_make_table_det(100, 100, 500, 400)])

        # Next 3 detections at position B (different)
        for _ in range(3):
            region.update([_make_table_det(200, 150, 600, 450)])

        bbox = region.get_bbox()
        # Buffer should only have position B entries, so median ≈ B
        assert abs(bbox[0] - 200) < 2
        assert abs(bbox[2] - 600) < 2

    def test_is_ready_after_enough_frames(self):
        """is_ready() returns True after 5 or more detections."""
        region = TableRegion()

        for i in range(5):
            region.update([_make_table_det(100, 100, 500, 400)])

        assert region.is_ready()
