# Racket Sports Vision Pipeline (Phase 1)

A high-performance computer vision foundation for racket sports (table tennis) video analysis. This project uses **YOLOv8** for object detection and a **Kalman Filter** for smooth trajectory tracking.

## Core Features
- **Object Detection**: Frame-by-frame detection of balls, tables, and players.
- **Ball Tracking**: Multi-frame tracking using an OpenCV Kalman Filter to handle occlusions and fast motion.
- **Region Mapping**: Automatic stabilization of table regions and net-line estimation.
- **Pipeline Orchestration**: End-to-end processing from raw video to annotated output and structured JSON logs.

## Project Structure
```
YOLO/
├── config/           # Tunable parameters (thresholds, colors, paths)
├── models/           # YOLO weight files (.pt)
├── utils/            # Core logic (detector, tracker, regions, video_io)
├── pipeline.py       # Main entry point
├── requirements.txt  # Dependencies
└── tests/            # Pytest suite
```

## Installation
1. Clone the repository.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

## Usage
Run the pipeline on a raw video file:
```bash
python pipeline.py --input input/match.mp4
```

Optional arguments:
- `--max-frames N`: Only process the first N frames (useful for testing).
- `--conf 0.4`: Set a custom detection confidence threshold.
- `--dry-run`: Run a smoke test with synthetic frames.

## Testing
Run the unit test suite:
```bash
pytest tests/
```

## Roadmap (Phase 2)
- Integration of custom-trained table tennis models for higher accuracy.
- Scoreboard detection and match event understanding.
- Highlights generation.

