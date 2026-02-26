"""
Centralized configuration for the Phase 1 Vision Pipeline.
All tunable parameters live here so nothing is hard-coded in logic modules.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ─── YOLO Detection ──────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.35

# COCO class names that map to our target objects.
# Adjust these if using a custom-trained model with different labels.
BALL_CLASS_NAMES = ["sports ball"]
TABLE_CLASS_NAMES = ["dining table"]
NET_CLASS_NAMES = []  # COCO has no "net" class; will rely on table midpoint
PLAYER_CLASS_NAMES = ["person"]

# Combined set for filtering detections
TARGET_CLASS_NAMES = BALL_CLASS_NAMES + TABLE_CLASS_NAMES + NET_CLASS_NAMES + PLAYER_CLASS_NAMES

# ─── Tracker (Kalman Filter) ─────────────────────────────────────────────────

TRACKER_MAX_AGE = 15             # Frames to keep a lost track alive
KALMAN_PROCESS_NOISE = 1e-2      # Q — process noise covariance scalar
KALMAN_MEASUREMENT_NOISE = 1e-1  # R — measurement noise covariance scalar
TRAJECTORY_TRAIL_LENGTH = 30     # How many past points to draw on the trail

# ─── Region Mapping ──────────────────────────────────────────────────────────

TABLE_BBOX_BUFFER_FRAMES = 30  # Frames of table detections to average over
TABLE_BBOX_PADDING = 10        # Extra pixels of padding around the stable bbox

# ─── Video Output ─────────────────────────────────────────────────────────────

OUTPUT_CODEC = "mp4v"  # FourCC codec for output video
ANNOTATION_COLORS = {
    "ball": (0, 255, 255),      # Cyan
    "table": (0, 255, 0),       # Green
    "net": (255, 0, 255),       # Magenta
    "player": (255, 165, 0),    # Orange
    "trajectory": (0, 200, 255),  # Gold
    "zone_left": (255, 0, 0),   # Blue (semi-transparent)
    "zone_right": (0, 0, 255),  # Red  (semi-transparent)
}
ANNOTATION_FONT_SCALE = 0.5
ANNOTATION_THICKNESS = 2
