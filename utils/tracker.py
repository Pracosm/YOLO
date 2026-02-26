"""
Ball tracker using an OpenCV Kalman Filter.

Maintains a single-object track for the ball, handles occlusion via prediction,
and provides trajectory history with interpolation for short gaps.
"""

from typing import NamedTuple, List, Optional

import cv2
import numpy as np

from config import settings
from .detector import Detection


class TrackPoint(NamedTuple):
    """A single point in the ball's trajectory."""
    frame_id: int
    x: float
    y: float
    confidence: float
    predicted: bool  # True if this point was predicted (no detection)


class BallTracker:
    """
    Tracks a single ball across frames using a Kalman filter.

    State vector: [x, y, vx, vy]
    Measurement vector: [x, y]
    """

    def __init__(
        self,
        process_noise: float = settings.KALMAN_PROCESS_NOISE,
        measurement_noise: float = settings.KALMAN_MEASUREMENT_NOISE,
        max_age: int = settings.TRACKER_MAX_AGE,
    ):
        self.max_age = max_age
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

        self._kf: Optional[cv2.KalmanFilter] = None
        self._age: int = 0            # Frames since last successful measurement
        self._initialized: bool = False
        self._trajectory: List[TrackPoint] = []

    def _init_kalman(self, x: float, y: float):
        """Initialize (or re-initialize) the Kalman filter at position (x, y)."""
        kf = cv2.KalmanFilter(4, 2)  # 4 state dims, 2 measurement dims

        # Transition matrix: constant velocity model
        kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)

        # Measurement matrix: we observe x, y directly
        kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        # Noise covariances
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * self.process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.measurement_noise
        kf.errorCovPost = np.eye(4, dtype=np.float32)

        # Initial state
        kf.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)

        self._kf = kf
        self._initialized = True
        self._age = 0

    def _pick_best_detection(
        self, ball_detections: List[Detection]
    ) -> Optional[Detection]:
        """
        If the filter is initialized, pick the detection closest to the
        predicted position. Otherwise, pick the highest-confidence detection.
        """
        if not ball_detections:
            return None

        if not self._initialized:
            return max(ball_detections, key=lambda d: d.confidence)

        # Predict next position
        predicted = self._kf.predict()
        px, py = float(predicted[0, 0]), float(predicted[1, 0])

        # Pick the detection closest to the predicted position
        def dist(d: Detection) -> float:
            return (d.center[0] - px) ** 2 + (d.center[1] - py) ** 2

        return min(ball_detections, key=dist)

    def update(self, ball_detections: List[Detection], frame_id: int):
        """
        Update the tracker with ball detections from a single frame.

        Parameters
        ----------
        ball_detections : list[Detection]
            Ball-class detections for this frame (may be empty).
        frame_id : int
            Current frame index (0-based).
        """
        best = self._pick_best_detection(ball_detections)

        if best is not None:
            cx, cy = best.center

            if not self._initialized:
                self._init_kalman(cx, cy)
            else:
                self._kf.predict()  # advance state
                measurement = np.array([[cx], [cy]], dtype=np.float32)
                self._kf.correct(measurement)

            self._age = 0
            state = self._kf.statePost
            self._trajectory.append(
                TrackPoint(
                    frame_id=frame_id,
                    x=float(state[0, 0]),
                    y=float(state[1, 0]),
                    confidence=best.confidence,
                    predicted=False,
                )
            )
        else:
            # No detection — predict only
            if self._initialized and self._age < self.max_age:
                predicted = self._kf.predict()
                self._age += 1
                self._trajectory.append(
                    TrackPoint(
                        frame_id=frame_id,
                        x=float(predicted[0, 0]),
                        y=float(predicted[1, 0]),
                        confidence=0.0,
                        predicted=True,
                    )
                )
            elif self._initialized and self._age >= self.max_age:
                # Track is dead — stop predicting
                pass

    def get_trajectory(self) -> List[TrackPoint]:
        """Return the full trajectory so far."""
        return list(self._trajectory)

    def get_recent_trail(
        self, n: int = settings.TRAJECTORY_TRAIL_LENGTH
    ) -> List[TrackPoint]:
        """Return the last *n* trajectory points (for drawing the trail)."""
        return self._trajectory[-n:]

    def is_active(self) -> bool:
        """Whether the tracker currently has an active (non-dead) track."""
        return self._initialized and self._age < self.max_age

    def interpolate_gaps(self) -> List[TrackPoint]:
        """
        Fill gaps in the trajectory where the track was dead (no entries).
        Uses linear interpolation between measured points.

        Returns the full trajectory with interpolated points inserted.
        """
        if len(self._trajectory) < 2:
            return list(self._trajectory)

        filled: List[TrackPoint] = []
        for i, pt in enumerate(self._trajectory):
            filled.append(pt)

            if i < len(self._trajectory) - 1:
                next_pt = self._trajectory[i + 1]
                gap = next_pt.frame_id - pt.frame_id

                if gap > 1:
                    # Linear interpolation
                    for g in range(1, gap):
                        t = g / gap
                        interp_x = pt.x + (next_pt.x - pt.x) * t
                        interp_y = pt.y + (next_pt.y - pt.y) * t
                        filled.append(
                            TrackPoint(
                                frame_id=pt.frame_id + g,
                                x=interp_x,
                                y=interp_y,
                                confidence=0.0,
                                predicted=True,
                            )
                        )

        self._trajectory = filled
        return list(self._trajectory)
