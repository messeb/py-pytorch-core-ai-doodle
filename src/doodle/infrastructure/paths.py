"""Where things live in this repository."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
CHECKPOINT = ARTIFACTS_DIR / "doodle.pt"
METRICS = ARTIFACTS_DIR / "metrics.json"
IOS_MODEL_DIR = ROOT / "ios" / "Model"
IOS_FIXTURES = ROOT / "ios" / "Tests" / "fixtures.json"
