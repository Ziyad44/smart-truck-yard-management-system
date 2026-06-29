"""Project path constants for cv-occupancy-tracking."""

from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = COMPONENT_ROOT / "data"
OUTPUT_DIR = COMPONENT_ROOT / "outputs"
ASSETS_DIR = COMPONENT_ROOT / "assets"

DEFAULT_VIDEO = DATA_DIR / "videos" / "warehouse_25_edited.mp4"
DEFAULT_REFERENCE = DATA_DIR / "reference.jpeg"
DEFAULT_GROUND_TRUTH = DATA_DIR / "ground_truth.json"
DEFAULT_OCCUPANCY_OUTPUT = OUTPUT_DIR / "staging_occupancy.json"
DEFAULT_PROOF_VIDEO = OUTPUT_DIR / "proof_video_spec2.mp4"
