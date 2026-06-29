"""Project path constants for gate-plate-capture."""

from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = COMPONENT_ROOT / "models"
DATA_DIR = COMPONENT_ROOT / "data"

DEFAULT_MODEL = MODELS_DIR / "best.pt"
DEFAULT_TEST_IMAGES = DATA_DIR / "test" / "images"
DEFAULT_TEST_LABELS = DATA_DIR / "test" / "labels"
