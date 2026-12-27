"""Stores trained weights together with the labels they belong to."""

from pathlib import Path

import torch

from ..domain.labels import LABELS
from .network import DoodleNet


def save_checkpoint(net: DoodleNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"classes": LABELS, "state_dict": net.state_dict()}, path)


def load_checkpoint(path: Path) -> DoodleNet:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run `uv run doodle-train` first")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["classes"] != LABELS:
        raise ValueError("LABELS changed since training, run `uv run doodle-train` again")
    net = DoodleNet()
    net.load_state_dict(checkpoint["state_dict"])
    return net.eval()
