"""
Phase 1 — Vision Pipeline Orchestrator.

Ties together detection, tracking, region mapping, and video I/O
to process a raw match video and produce:

1. An annotated output video with bounding boxes, trajectory, and zones.
2. A JSON file with frame-level tracking data.

Usage::

    python pipeline.py --input input/match.mp4
    python pipeline.py --input input/match.mp4 --output output/match_annotated.mp4
    python pipeline.py --dry-run  # Quick smoke test (synthetic frames)
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings
from utils.detector import ObjectDetector
from utils.tracker import BallTracker
from utils.regions import TableRegion
from utils.video_io import VideoReader, VideoWriter, draw_annotations


def run(
    video_path: str,
    output_path: str,
    model_path: str = settings.YOLO_MODEL_PATH,
    conf_threshold: float = settings.CONFIDENCE_THRESHOLD,
    max_frames: int = None,
):
    """
    Process a video end-to-end: detect → track → annotate → export.

    Parameters
    ----------
    video_path : str
        Path to the input video file.
    output_path : str
        Path to save the annotated output video.
    model_path : str
        Path to the YOLO model weights.
    conf_threshold : float
        Minimum detection confidence.
    """
    print(f"[Pipeline] Loading model from {model_path}")
    detector = ObjectDetector(model_path=model_path, conf_threshold=conf_threshold)
    tracker = BallTracker()
    region = TableRegion()

    print(f"[Pipeline] Opening video: {video_path}")
    with VideoReader(video_path) as reader:
        fps = reader.fps
        w, h = reader.width, reader.height
        total = reader.total_frames
        print(f"[Pipeline] Video: {w}x{h} @ {fps:.1f} FPS, {total} frames")

        with VideoWriter(output_path, fps, w, h) as writer:
            ball_det_count = 0
            start_time = time.time()

            for frame_id, frame in reader.frames():
                if max_frames is not None and frame_id >= max_frames:
                    print(f"[Pipeline] Reached max-frames limit ({max_frames}). Stopping early.")
                    break

                # ── Detect ────────────────────────────────────────────
                detections = detector.detect(frame)
                ball_dets = detector.detect_balls(detections)
                table_dets = detector.detect_tables(detections)

                # ── Track ─────────────────────────────────────────────
                tracker.update(ball_dets, frame_id)
                ball_det_count += len(ball_dets)

                # ── Region ────────────────────────────────────────────
                region.update(table_dets)

                # ── Annotate ──────────────────────────────────────────
                trail = tracker.get_recent_trail()
                table_bbox = region.get_bbox()
                net_x = region.get_net_line()
                annotated = draw_annotations(
                    frame, detections, trail, table_bbox, net_x
                )

                writer.write(annotated)

                # Progress (every 100 frames)
                if frame_id % 100 == 0 and frame_id > 0:
                    elapsed = time.time() - start_time
                    pct = (frame_id / total) * 100 if total > 0 else 0
                    print(
                        f"  [{frame_id}/{total}] {pct:.0f}%  |  "
                        f"{frame_id / elapsed:.1f} fps"
                    )

    elapsed = time.time() - start_time
    trajectory = tracker.interpolate_gaps()

    # ── Export tracking data as JSON ──────────────────────────────────────
    tracking_data = {
        "video": video_path,
        "total_frames": total,
        "fps": fps,
        "resolution": [w, h],
        "ball_detections": ball_det_count,
        "track_coverage_pct": round(
            (len(trajectory) / total) * 100, 1
        ) if total > 0 else 0,
        "table_bbox": list(region.get_bbox()) if region.get_bbox() else None,
        "net_x": region.get_net_line(),
        "trajectory": [
            {
                "frame_id": pt.frame_id,
                "x": round(pt.x, 1),
                "y": round(pt.y, 1),
                "confidence": round(pt.confidence, 3),
                "predicted": pt.predicted,
            }
            for pt in trajectory
        ],
    }

    json_path = output_path.rsplit(".", 1)[0] + "_tracking.json"
    with open(json_path, "w") as f:
        json.dump(tracking_data, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Frames processed : {total}")
    print(f"  Ball detections  : {ball_det_count}")
    print(f"  Track coverage   : {tracking_data['track_coverage_pct']}%")
    print(f"  Processing time  : {elapsed:.1f}s ({total / elapsed:.1f} fps)")
    print(f"  Output video     : {output_path}")
    print(f"  Tracking JSON    : {json_path}")
    print("=" * 60)


def dry_run(model_path: str = settings.YOLO_MODEL_PATH):
    """
    Quick smoke test: process 10 synthetic black frames to verify the
    pipeline wires together without errors.
    """
    print("[Dry Run] Creating synthetic frames…")
    detector = ObjectDetector(model_path=model_path)
    tracker = BallTracker()
    region = TableRegion()

    for i in range(10):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)
        ball_dets = detector.detect_balls(detections)
        table_dets = detector.detect_tables(detections)
        tracker.update(ball_dets, i)
        region.update(table_dets)
        trail = tracker.get_recent_trail()
        draw_annotations(frame, detections, trail, region.get_bbox(), region.get_net_line())

    print("[Dry Run] ✓ Pipeline executed 10 frames without errors.")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Phase 1 Vision Pipeline — Ball, Table & Net Detection + Tracking"
    )
    parser.add_argument(
        "--input", "-i", type=str, default=None,
        help="Path to input video (e.g. input/match.mp4)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Path for annotated output video (default: output/<input_name>_annotated.mp4)",
    )
    parser.add_argument(
        "--model", "-m", type=str, default=settings.YOLO_MODEL_PATH,
        help=f"Path to YOLO model weights (default: {settings.YOLO_MODEL_PATH})",
    )
    parser.add_argument(
        "--conf", "-c", type=float, default=settings.CONFIDENCE_THRESHOLD,
        help=f"Detection confidence threshold (default: {settings.CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--max-frames", "-n", type=int, default=None,
        help="Maximum number of frames to process",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run a quick smoke test with synthetic frames (no video needed)",
    )
    args = parser.parse_args()

    if args.dry_run:
        dry_run(model_path=args.model)
        return

    if args.input is None:
        parser.error("--input is required unless --dry-run is set")

    if not os.path.isfile(args.input):
        parser.error(f"Input file not found: {args.input}")

    if args.output is None:
        base = os.path.splitext(os.path.basename(args.input))[0]
        args.output = os.path.join(settings.OUTPUT_DIR, f"{base}_annotated.mp4")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    run(
        video_path=args.input,
        output_path=args.output,
        model_path=args.model,
        conf_threshold=args.conf,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
