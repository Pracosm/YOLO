"""
Unit tests for utils.tracker.BallTracker.

Tests Kalman filter tracking, gap handling, trajectory interpolation,
and multi-detection selection.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.tracker import BallTracker, TrackPoint
from utils.detector import Detection


def _make_ball_det(cx, cy, conf=0.9):
    """Helper to create a ball Detection at (cx, cy)."""
    size = 10
    return Detection(
        class_name="sports ball",
        bbox=(cx - size, cy - size, cx + size, cy + size),
        confidence=conf,
        center=(cx, cy),
    )


class TestBallTracker:
    """Tests for BallTracker."""

    def test_initial_detection_starts_track(self):
        """First detection should initialize the Kalman filter."""
        tracker = BallTracker()
        assert not tracker.is_active()

        tracker.update([_make_ball_det(100, 200)], frame_id=0)
        assert tracker.is_active()

        trajectory = tracker.get_trajectory()
        assert len(trajectory) == 1
        assert abs(trajectory[0].x - 100) < 1
        assert abs(trajectory[0].y - 200) < 1
        assert trajectory[0].predicted is False

    def test_continuous_tracking(self):
        """Multiple sequential detections produce a smooth trajectory."""
        tracker = BallTracker()

        positions = [(100 + i * 5, 200) for i in range(10)]
        for i, (x, y) in enumerate(positions):
            tracker.update([_make_ball_det(x, y)], frame_id=i)

        trajectory = tracker.get_trajectory()
        assert len(trajectory) == 10
        # All should be measured (not predicted)
        assert all(not pt.predicted for pt in trajectory)

    def test_prediction_on_missing_detection(self):
        """When no ball is detected, tracker should predict for max_age frames."""
        tracker = BallTracker(max_age=5)

        # First 3 frames: ball detected
        for i in range(3):
            tracker.update([_make_ball_det(100 + i * 10, 200)], frame_id=i)

        # Next 5 frames: no detection — should get predictions
        for i in range(3, 8):
            tracker.update([], frame_id=i)

        trajectory = tracker.get_trajectory()
        # 3 measured + 5 predicted = 8
        assert len(trajectory) == 8
        # Last 5 should be predicted
        for pt in trajectory[3:]:
            assert pt.predicted is True

    def test_track_dies_after_max_age(self):
        """After max_age frames without detection, track goes inactive."""
        tracker = BallTracker(max_age=3)

        tracker.update([_make_ball_det(100, 200)], frame_id=0)
        for i in range(1, 5):
            tracker.update([], frame_id=i)

        assert not tracker.is_active()
        # Should have 1 measured + 3 predicted = 4 (not 5, since track is dead at frame 4)
        assert len(tracker.get_trajectory()) == 4

    def test_picks_closest_detection(self):
        """When multiple balls are detected, tracker picks the one closest to prediction."""
        tracker = BallTracker()

        # Initialize at (100, 200)
        tracker.update([_make_ball_det(100, 200)], frame_id=0)

        # Second frame: two detections — one close, one far
        close = _make_ball_det(105, 200, conf=0.6)
        far = _make_ball_det(500, 400, conf=0.95)  # Higher confidence but far away
        tracker.update([close, far], frame_id=1)

        trajectory = tracker.get_trajectory()
        # The tracked point should be near (105, 200), not (500, 400)
        assert abs(trajectory[1].x - 105) < 15

    def test_interpolate_gaps(self):
        """interpolate_gaps() fills missing frame entries with linear interpolation."""
        tracker = BallTracker(max_age=0)  # Don't predict during gaps

        # Frame 0 and frame 4 — gap of 3 frames
        tracker.update([_make_ball_det(100, 100)], frame_id=0)
        # frames 1-3: no detections, no predictions (max_age=0)
        for i in range(1, 4):
            tracker.update([], frame_id=i)
        # Re-initialize at frame 4 by giving it a detection
        # (Since track is dead, we need to manually test interpolation on existing data)
        # Let's use a tracker with normal max_age but test interpolation differently

        tracker2 = BallTracker(max_age=20)
        tracker2.update([_make_ball_det(100, 100)], frame_id=0)
        tracker2.update([_make_ball_det(200, 200)], frame_id=5)

        original_len = len(tracker2.get_trajectory())
        filled = tracker2.interpolate_gaps()

        # Should have interpolated points for frames 1-4
        assert len(filled) >= original_len
        frame_ids = {pt.frame_id for pt in filled}
        for fid in range(0, 6):
            assert fid in frame_ids, f"Frame {fid} missing after interpolation"

    def test_recent_trail(self):
        """get_recent_trail(n) returns the last n points."""
        tracker = BallTracker()

        for i in range(20):
            tracker.update([_make_ball_det(100 + i, 200)], frame_id=i)

        trail = tracker.get_recent_trail(5)
        assert len(trail) == 5
        assert trail[-1].frame_id == 19

    def test_empty_detections(self):
        """Tracker handles empty detection lists gracefully before initialization."""
        tracker = BallTracker()
        tracker.update([], frame_id=0)
        tracker.update([], frame_id=1)
        assert not tracker.is_active()
        assert len(tracker.get_trajectory()) == 0
