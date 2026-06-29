# CV Occupancy Tracking

Real-time warehouse staging-area occupancy detection from a fixed camera feed. The pipeline divides a region of interest (ROI) into a grid, classifies each cell as occupied or empty, and publishes periodic occupancy status as JSON.

## Purpose

Monitor pallet/box occupancy on a warehouse staging floor using computer vision instead of manual checks. Designed for integration with a broader logistics system (see `backend-simulation/` at the repository root).

## Overview

The system reads video from a file or webcam, crops to a yellow-tape ROI, overlays a configurable grid (default 4×14), and runs a hybrid detector on each cell. Results are smoothed over several frames, visualized in an OpenCV window, and written to JSON on a fixed refresh interval (≤ 5 seconds).

Supporting tools let you manually label ground truth and generate an accuracy proof video against those labels.

## Method / Pipeline

```
Video source → ROI extraction → Grid segmentation → Hybrid per-cell classifier → Temporal filter → Status JSON + visualization
```

**Hybrid detector (v4.1)** combines:

1. **Yellow-tape blindness** — HSV mask removes floor tape so it cannot trigger false positives.
2. **Relative color saturation** — compares each cell to the floor average to detect colored boxes.
3. **Dynamic Canny edges** — brightness-adaptive edge detection for monochrome objects.
4. **Temporal majority vote** — stabilizes occupancy over the last N frames.

**Frame-loss handling:** on read failure, the pipeline freezes the last valid occupancy output, logs the event, and retries reconnection without corrupting state.

## Folder Structure

```
cv-occupancy-tracking/
├── README.md
├── requirements.txt
├── src/
│   ├── pipeline.py              # Main occupancy pipeline
│   ├── labeling_tool.py         # Interactive ground-truth labeling
│   ├── generate_proof_video.py  # Accuracy proof video generator
│   └── paths.py                 # Project path constants
├── data/
│   ├── reference.jpeg           # Empty-floor baseline image
│   ├── ground_truth.json        # Manually labeled frame annotations
│   └── videos/
│       └── warehouse_25_edited.mp4
├── outputs/
│   ├── staging_occupancy.json   # Sample pipeline run output
│   └── proof_video_spec2.mp4    # Sample accuracy proof video
└── assets/
    ├── ground_truth_labeling.png
    ├── frame_by_frame_comparison.png
    └── accuracy_console_output.png
```

## Installation

Python 3.10–3.12 recommended (3.14 may work but is less tested).

```bash
cd cv-occupancy-tracking
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Dependencies

| Package | Role |
|---------|------|
| `opencv-contrib-python` | Video I/O, image processing, visualization |
| `numpy` | Grid and array operations |

## How to Run

All commands are run from the `cv-occupancy-tracking/` directory.

### 1. Main pipeline (live occupancy)

```bash
python src/pipeline.py
```

- **Q** or **Esc** — quit  
- **F** — toggle fullscreen  

Writes fresh records to `outputs/staging_occupancy.json`.

### 2. Ground-truth labeling (optional, for evaluation)

```bash
python src/labeling_tool.py
```

| Key | Action |
|-----|--------|
| Space | Pause / resume |
| Left / Right | Step frames (while paused) |
| Click | Toggle cell occupied / empty |
| S | Save annotation for current frame |
| Z | Undo last save |
| Q / Esc | Quit and write `data/ground_truth.json` |

### 3. Accuracy proof video

```bash
python src/generate_proof_video.py
```

Compares detector output to `data/ground_truth.json` frame-by-frame and writes `outputs/proof_video_spec2.mp4`.

## Example Usage

Edit defaults in `src/pipeline.py` (`StagingConfig`) or adjust paths in `src/paths.py`:

```python
config = StagingConfig(
    video_source_type="video_file",       # or "webcam"
    video_source_path=str(DEFAULT_VIDEO),
    reference_frame_path=str(DEFAULT_REFERENCE),
    grid_rows=4,
    grid_cols=14,
    target_refresh_seconds=2.0,
    camera_id="CAMERA_04",
)
```

For webcam input, set `video_source_type="webcam"` and ignore `video_source_path`.

## Results

Example outputs from the included evaluation run:

### Ground-truth labeling

Manual cell annotations using the labeling tool:

![Ground-truth labeling](assets/ground_truth_labeling.png)

### Frame-by-frame comparison

Detector vs. ground truth (green = correct, red = incorrect):

![Frame-by-frame comparison](assets/frame_by_frame_comparison.png)

### Console accuracy summary

From `generate_proof_video.py` on the bundled video and ground truth:

![Accuracy console output](assets/accuracy_console_output.png)

| Metric | Value |
|--------|-------|
| Frames evaluated | 663 |
| Cells checked | 37,072 |
| Correct detections | 35,129 |
| **Final accuracy** | **94.76%** |
| Spec 2 status (≥ 90%) | PASS |

A rendered proof video is included at `outputs/proof_video_spec2.mp4`.

Sample live-pipeline JSON output: `outputs/staging_occupancy.json`.
