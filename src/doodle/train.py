"""Train DoodleNet and save the checkpoint with the best validation accuracy."""

import argparse
import json
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import TensorDataset

from .config import ARTIFACTS_DIR, CHECKPOINT, CLASSES, METRICS
from .data import load_split
from .model import DoodleNet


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
def predict(model: nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    return torch.cat([model(b.to(device)).argmax(1).cpu() for b in images.split(1024)])


def accuracy(model: nn.Module, split: TensorDataset, device: torch.device) -> float:
    images, labels = split.tensors
    return (predict(model, images, device) == labels).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    images, labels = (t.to(device) for t in load_split("train").tensors)
    val, test = load_split("val"), load_split("test")

    model = DoodleNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * math.ceil(len(images) / args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps)
    print(f"{len(images)} drawings, {len(CLASSES)} classes, device={device}")

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(images), device=device).split(args.batch_size):
            loss = F.cross_entropy(
                model(augment(images[batch])), labels[batch], label_smoothing=0.05
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(batch)
        val_accuracy = accuracy(model, val, device)
        print(f"epoch {epoch:2d}  loss {total.item() / len(images):.4f}  val {val_accuracy:.4f}")
        if val_accuracy > best:
            best = val_accuracy
            torch.save({"classes": CLASSES, "state_dict": model.state_dict()}, CHECKPOINT)

    # The test split is touched once, with the checkpoint chosen on validation data.
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True)["state_dict"])
    predictions, targets = predict(model, test.tensors[0], device), test.tensors[1]
    hits = predictions == targets
    per_class = {c: hits[targets == i].float().mean().item() for i, c in enumerate(CLASSES)}
    metrics = {
        "val_accuracy": round(best, 4),
        "test_accuracy": round(hits.float().mean().item(), 4),
        "test_accuracy_per_class": {c: round(a, 4) for c, a in per_class.items()},
    }
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
