"""Use case: convert the trained classifier, check it, and only then hand it to the app."""

import asyncio
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from coreai.authoring import AIModelAsset

from ..domain.contract import MODEL_NAME, TOLERANCE, is_faithful
from ..domain.labels import LABELS
from ..infrastructure.coreai import convert, run_coreai


class UnfaithfulModelError(Exception):
    """The converted model does not behave like the PyTorch model."""


@dataclass(frozen=True)
class Verification:
    drawings: int
    max_difference: float
    pytorch_accuracy: float
    coreai_accuracy: float


def verify(
    asset: AIModelAsset, model: torch.nn.Module, images: torch.Tensor, label_indices: torch.Tensor
) -> Verification:
    """Compare Core AI with PyTorch. Raises UnfaithfulModelError if they disagree."""
    with torch.no_grad():
        expected = model(images).numpy()
    actual = asyncio.run(run_coreai(asset, images))
    max_difference = float(np.abs(expected - actual).max())
    if not is_faithful(max_difference):
        raise UnfaithfulModelError(
            f"Core AI and PyTorch differ by {max_difference}, allowed is {TOLERANCE}"
        )
    targets = label_indices.numpy()
    return Verification(
        drawings=len(images),
        max_difference=max_difference,
        pytorch_accuracy=float((expected.argmax(1) == targets).mean()),
        coreai_accuracy=float((actual.argmax(1) == targets).mean()),
    )


def publish_model(
    model: torch.nn.Module, images: torch.Tensor, label_indices: torch.Tensor, output: Path
) -> Verification:
    """Write the model and labels to `output`. A model that fails verification changes nothing."""
    with tempfile.TemporaryDirectory() as staging:
        staged = Path(staging) / f"{MODEL_NAME}.aimodel"
        verification = verify(convert(model, staged), model, images, label_indices)

        output.mkdir(parents=True, exist_ok=True)
        target = output / staged.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(staged, target)
        (output / "labels.json").write_text(json.dumps(LABELS, indent=2) + "\n")
    return verification
