"""Settings shared by data preparation, training and export."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
CHECKPOINT = ARTIFACTS_DIR / "doodle.pt"
METRICS = ARTIFACTS_DIR / "metrics.json"

# Everything the iOS app needs is written here by `doodle-export`.
IOS_MODEL_DIR = ROOT / "ios" / "Model"
IOS_FIXTURES = ROOT / "ios" / "Tests" / "fixtures.json"
MODEL_NAME = "DoodleClassifier"

IMAGE_SIZE = 28

# Order defines the model's output indices. Any Quick, Draw! category works:
# https://github.com/googlecreativelab/quickdraw-dataset/blob/master/categories.txt
CLASSES = [
    "apple", "banana", "bicycle", "book", "car",
    "cat", "clock", "cloud", "cup", "envelope",
    "eye", "fish", "flower", "house", "key",
    "lightning", "star", "sun", "tree", "umbrella",
]  # fmt: skip

# Drawings per class, taken in order from the start of each Quick, Draw! file.
TRAIN_PER_CLASS = 5000
VAL_PER_CLASS = 500
TEST_PER_CLASS = 500
TOTAL_PER_CLASS = TRAIN_PER_CLASS + VAL_PER_CLASS + TEST_PER_CLASS
