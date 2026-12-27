"""Command line entry points."""

import argparse
import json
from pathlib import Path

import torch

from .infrastructure.paths import CHECKPOINT, IOS_FIXTURES, IOS_MODEL_DIR

# Test drawings per label that `doodle-export` compares between PyTorch and Core AI.
VERIFY_PER_LABEL = 25


def data() -> None:
    """Download the training data."""
    from .application.prepare_data import prepare_data

    argparse.ArgumentParser(description=data.__doc__).parse_args()
    for path in prepare_data():
        print(f"ready: {path.name}")


def train() -> None:
    """Train the classifier and save the best checkpoint."""
    from .application.train_classifier import train_classifier

    parser = argparse.ArgumentParser(description=train.__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    metrics = train_classifier(args.epochs, args.batch_size, args.lr, args.seed)
    print(json.dumps(metrics, indent=2))


def export() -> None:
    """Convert the trained checkpoint to a Core AI model and check it against PyTorch."""
    from .application.publish_model import publish_model
    from .domain.labels import LABELS
    from .infrastructure.checkpoint import load_checkpoint
    from .infrastructure.network import ProbabilityModel
    from .infrastructure.quickdraw import load_split
    from .infrastructure.swift_fixtures import write_fixtures

    parser = argparse.ArgumentParser(description=export.__doc__)
    parser.add_argument("--output", type=Path, default=IOS_MODEL_DIR)
    parser.add_argument(
        "--fixtures", type=int, default=0, metavar="N",
        help="also regenerate the Swift test fixtures with N drawings per label",
    )  # fmt: skip
    args = parser.parse_args()

    model = ProbabilityModel(load_checkpoint(CHECKPOINT)).eval()
    images, targets = load_split("test").tensors
    picks = torch.cat([torch.where(targets == i)[0][:VERIFY_PER_LABEL] for i in range(len(LABELS))])
    result = publish_model(model, images[picks], targets[picks], args.output)
    print(f"published to {args.output}, checked with {result.drawings} test drawings")
    print(f"  max probability difference: {result.max_difference:.2e}")
    print(f"  accuracy PyTorch: {result.pytorch_accuracy:.4f}")
    print(f"  accuracy Core AI: {result.coreai_accuracy:.4f}")
    if args.fixtures:
        count = write_fixtures(model, args.fixtures, IOS_FIXTURES)
        print(f"wrote {count} fixtures to {IOS_FIXTURES}")
