# Gate Plate Capture

Saudi (KSA) license plate detection and English-character OCR for gate entry capture. Uses a custom YOLOv8 detector to localize plates, then EasyOCR with KSA-specific preprocessing to read the English letters and digits.

## Purpose

Automatically detect and read vehicle license plates at a warehouse gate, producing structured plate text for downstream access-control or logging systems.

## Overview

The capture pipeline runs YOLO plate detection on webcam or video frames, crops each detection, splits the plate into digit and letter regions following the KSA layout, and applies multi-variant OCR. A spatial voting buffer stabilizes reads across frames before printing or overlaying the result.

A separate evaluation script measures image-level detection accuracy against a labeled YOLO test set.

## Method / Pipeline

```
Video / webcam frame
    → YOLO plate detection (best.pt)
    → Crop plate region
    → Split KSA layout (digits left, letters right on English row)
    → OCR variants (grayscale + adaptive threshold)
    → Character cleaning & format validation (3 letters + 1–4 digits)
    → Spatial stable vote across frames
    → Overlay label + console output
```

**KSA plate format enforced:** exactly 3 English letters and 1–4 digits (e.g. `ABC 1234`).

## Folder Structure

```
gate-plate-capture/
├── README.md
├── requirements.txt
├── src/
│   ├── plate_capture.py   # Live detection + OCR pipeline
│   ├── evaluate.py        # Image-level model evaluation
│   └── paths.py           # Project path constants
├── models/
│   └── best.pt            # Trained YOLOv8 weights
└── data/
    └── test/
        ├── images/        # 86 labeled test images
        └── labels/        # YOLO-format annotations
```

## Installation

Python 3.10–3.12 recommended.

```bash
cd gate-plate-capture
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

On first run, EasyOCR downloads its English recognition model automatically.

If the camera window does not open on Windows:

```bash
pip uninstall opencv-python-headless -y
pip uninstall opencv-python -y
pip install opencv-python
```

## Dependencies

| Package | Role |
|---------|------|
| `ultralytics` | YOLOv8 plate detection |
| `easyocr` | English OCR on plate crops |
| `opencv-python` | Video I/O and preprocessing |
| `torch` / `torchvision` | Model inference backend |

## How to Run

All commands are run from the `gate-plate-capture/` directory.

### Live capture — webcam

```bash
python src/plate_capture.py --show
```

### Live capture — video file

```bash
python src/plate_capture.py --source path/to/video.mp4 --show --save --output outputs/result.mp4
```

### Model evaluation (detection only)

```bash
python src/evaluate.py
```

### Box-level evaluation (precision / recall)

`plate_capture.py` also supports YOLO box-level metrics:

```bash
python src/plate_capture.py --eval
```

## Example Usage

```bash
# Webcam with frame skipping for speed
python src/plate_capture.py --show --frame-skip 2

# Lower detection threshold
python src/plate_capture.py --show --conf 0.30

# OCR debug output
python src/plate_capture.py --show --debug

# Custom model or test set paths
python src/evaluate.py --model models/best.pt --test-images data/test/images --test-labels data/test/labels
```

### Useful options (`plate_capture.py`)

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `models/best.pt` | YOLO weights path |
| `--source` | `0` (webcam) | Video file or camera index |
| `--conf` | `0.35` | Detection confidence threshold |
| `--frame-skip` | `2` | Process every Nth frame |
| `--show` | off | Display live window |
| `--save` | off | Write annotated video |
| `--debug` | off | Print OCR debug lines |

**Controls:** Q or Esc to quit the preview window.

## Results

Image-level evaluation on the bundled test set (`python src/evaluate.py`):

| Metric | Value |
|--------|-------|
| Test images | 86 |
| Correct predictions | 75 |
| Incorrect predictions | 11 |
| **Detection accuracy** | **87.21%** |
| Status (≥ 85% threshold in script) | PASS |

An image counts as correct only when every ground-truth plate in that image is matched by a same-class prediction with IoU ≥ 0.5.

No sample annotated output images are included in this component; run live capture with `--show` and `--save` to generate visual examples.
