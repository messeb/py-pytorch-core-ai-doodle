"""Use case: train the classifier and keep the weights with the best validation accuracy."""

import json
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import TensorDataset

from ..domain.labels import LABELS
from ..infrastructure.checkpoint import load_checkpoint, save_checkpoint
from ..infrastructure.network import DoodleNet
from ..infrastructure.paths import CHECKPOINT, METRICS
from ..infrastructure.quickdraw import load_split


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def augment(images: torch.Tensor) -> torch.Tensor:
    """Random rotation (±15°), scale (±15%) and shift (±2 px) per image."""
    n, device = len(images), images.device

    def uniform(limit: float) -> torch.Tensor:
        return (torch.rand(n, device=device) * 2 - 1) * limit

    angle, scale = uniform(math.radians(15)), 1 + uniform(0.15)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    shift = 2 / 14  # 2 px in the [-1, 1] coordinates used by affine_grid
    theta = torch.stack(
        [
            torch.stack([cos, -sin, uniform(shift)], dim=1),
            torch.stack([sin, cos, uniform(shift)], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


@torch.no_grad()
def predict_label_indices(
    model: nn.Module, images: torch.Tensor, device: torch.device
) -> torch.Tensor:
    model.eval()
    return torch.cat([model(b.to(device)).argmax(1).cpu() for b in images.split(1024)])


def accuracy(model: nn.Module, split: TensorDataset, device: torch.device) -> float:
    images, label_indices = split.tensors
    return (predict_label_indices(model, images, device) == label_indices).float().mean().item()


def fit(net: DoodleNet, device: torch.device, epochs: int, batch_size: int, lr: float) -> float:
    """Train `net`, checkpoint the best epoch and return its validation accuracy."""
    images, targets = (t.to(device) for t in load_split("train").tensors)
    val = load_split("val")
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * math.ceil(len(images) / batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps)
    print(f"{len(images)} drawings, {len(LABELS)} labels, device={device}")

    best = 0.0
    for epoch in range(1, epochs + 1):
        net.train()
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(images), device=device).split(batch_size):
            logits = net(augment(images[batch]))
            loss = F.cross_entropy(logits, targets[batch], label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(batch)
        val_accuracy = accuracy(net, val, device)
        print(f"epoch {epoch:2d}  loss {total.item() / len(images):.4f}  val {val_accuracy:.4f}")
        if val_accuracy > best:
            best = val_accuracy
            save_checkpoint(net, CHECKPOINT)
    return best


def evaluate(net: DoodleNet, device: torch.device) -> dict:
    images, targets = load_split("test").tensors
    hits = (predict_label_indices(net, images, device) == targets).float()
    return {
        "test_accuracy": round(hits.mean().item(), 4),
        "test_accuracy_per_class": {
            label: round(hits[targets == i].mean().item(), 4) for i, label in enumerate(LABELS)
        },
    }


def train_classifier(epochs: int, batch_size: int, lr: float, seed: int) -> dict:
    torch.manual_seed(seed)
    device = pick_device()
    best = fit(DoodleNet().to(device), device, epochs, batch_size, lr)
    # The test split is touched once, with the checkpoint chosen on validation data.
    metrics = {"val_accuracy": round(best, 4)}
    metrics |= evaluate(load_checkpoint(CHECKPOINT).to(device), device)
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
