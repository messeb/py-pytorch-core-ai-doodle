"""Writes the examples that the Swift tests use to check the published model."""

import json
from pathlib import Path

import torch

from ..domain.labels import LABELS
from ..domain.splits import SPLITS
from .quickdraw import download_strokes, load_bitmaps, to_images


def write_fixtures(model: torch.nn.Module, per_label: int, path: Path) -> int:
    """Save unseen test drawings as strokes + bitmap + PyTorch output. Returns the count."""
    fixtures = []
    for label in LABELS:
        bitmaps = load_bitmaps(label, "test")[:per_label]
        drawings = download_strokes(label, SPLITS["test"].start, per_label)
        with torch.no_grad():
            outputs = model(to_images(bitmaps))
        for strokes, bitmap, probabilities in zip(drawings, bitmaps, outputs, strict=True):
            fixtures.append(
                {
                    "label": label,
                    "strokes": strokes,
                    "bitmap": bitmap.tolist(),
                    "probabilities": [round(p, 6) for p in probabilities.tolist()],
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixtures, separators=(",", ":")) + "\n")
    return len(fixtures)
