"""A small CNN for 28x28 doodles."""

import torch
from torch import nn

from ..domain.contract import IMAGE_SIZE
from ..domain.labels import LABELS


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class DoodleNet(nn.Module):
    """(N, 1, 28, 28) images in [0, 1] -> (N, labels) logits."""

    def __init__(self, labels: int = len(LABELS)) -> None:
        super().__init__()
        self.features = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128))
        side = IMAGE_SIZE // 2**3  # each block halves the image
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * side * side, labels)
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(image))


class ProbabilityModel(nn.Module):
    """What ships in the app: the network plus softmax, so Swift gets probabilities."""

    def __init__(self, net: DoodleNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(image), dim=-1)
