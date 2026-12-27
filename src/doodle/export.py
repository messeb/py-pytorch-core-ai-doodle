"""Convert the trained checkpoint to a Core AI `.aimodel` and check it against PyTorch."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import AIModelAssetMetadata, NDArray
from coreai_torch import TorchConverter, get_decomp_table

from .config import (
    CHECKPOINT,
    CLASSES,
    DATA_DIR,
    IMAGE_SIZE,
    IOS_FIXTURES,
    IOS_MODEL_DIR,
    MODEL_NAME,
)
from .data import SPLITS, download_strokes, load_split
from .model import DoodleClassifier, DoodleNet

INPUT_NAME = "image"
OUTPUT_NAME = "probabilities"
TOLERANCE = 1e-2


def load_classifier() -> DoodleClassifier:
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    if checkpoint["classes"] != CLASSES:
        raise ValueError("CLASSES changed since training, run `uv run doodle-train` again")
    net = DoodleNet()
    net.load_state_dict(checkpoint["state_dict"])
    return DoodleClassifier(net).eval()


def convert(model: torch.nn.Module, path: Path) -> AIModelAsset:
    example = (torch.zeros(1, 1, IMAGE_SIZE, IMAGE_SIZE),)
    exported = torch.export.export(model, args=example).run_decompositions(get_decomp_table())
    program = (
        TorchConverter()
        .add_exported_program(exported, input_names=[INPUT_NAME], output_names=[OUTPUT_NAME])
        .to_coreai()
    )
    metadata = AIModelAssetMetadata()
    metadata.author = "doodle-coreai demo"
    metadata.license = "Training data: Quick, Draw! by Google, CC BY 4.0"
    metadata.model_description = (
        "Classifies a 28x28 grayscale doodle (ink = 1, paper = 0) into "
        f"{len(CLASSES)} categories: {', '.join(CLASSES)}."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    return program.save_asset(path, metadata)


async def run_coreai(asset: AIModelAsset, images: torch.Tensor) -> np.ndarray:
    """Run images one at a time, the way the app does."""
    results = []
    async with asset.executable() as model:
        function = model.load_function("main")
        for image in images:
            batch = np.ascontiguousarray(image.unsqueeze(0).numpy())
            outputs = await function({INPUT_NAME: NDArray(batch)})
            results.append(np.array(outputs[OUTPUT_NAME].numpy()))
    return np.concatenate(results)


def verify(asset: AIModelAsset, model: torch.nn.Module, per_class: int = 25) -> None:
    images, labels = load_split("test").tensors
    picks = torch.cat([torch.where(labels == i)[0][:per_class] for i in range(len(CLASSES))])
    images, labels = images[picks], labels[picks].numpy()
    with torch.no_grad():
        expected = model(images).numpy()
    actual = asyncio.run(run_coreai(asset, images))

    difference = float(np.abs(expected - actual).max())
    print(f"checked {len(images)} test drawings")
    print(f"  max probability difference: {difference:.2e}")
    print(f"  accuracy PyTorch: {(expected.argmax(1) == labels).mean():.4f}")
    print(f"  accuracy Core AI: {(actual.argmax(1) == labels).mean():.4f}")
    if difference > TOLERANCE:
        raise SystemExit(f"Core AI and PyTorch disagree by more than {TOLERANCE}")


def write_fixtures(model: torch.nn.Module, per_class: int) -> None:
    """Save unseen test drawings as strokes + bitmap + PyTorch output for the Swift tests."""
    start = SPLITS["test"].start
    fixtures = []
    for name in CLASSES:
        bitmaps = np.load(DATA_DIR / f"{name}.npy", mmap_mode="r")[start : start + per_class]
        for strokes, bitmap in zip(download_strokes(name, start, per_class), bitmaps, strict=True):
            image = torch.from_numpy(bitmap / np.float32(255)).view(1, 1, IMAGE_SIZE, IMAGE_SIZE)
            with torch.no_grad():
                probabilities = model(image)[0]
            fixtures.append(
                {
                    "label": name,
                    "strokes": strokes,
                    "bitmap": bitmap.tolist(),
                    "probabilities": [round(p, 6) for p in probabilities.tolist()],
                }
            )
    IOS_FIXTURES.parent.mkdir(parents=True, exist_ok=True)
    IOS_FIXTURES.write_text(json.dumps(fixtures, separators=(",", ":")) + "\n")
    print(f"wrote {len(fixtures)} fixtures to {IOS_FIXTURES}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=IOS_MODEL_DIR)
    parser.add_argument(
        "--fixtures", type=int, default=0, metavar="N",
        help="also regenerate the Swift test fixtures with N drawings per class",
    )  # fmt: skip
    args = parser.parse_args()

    model = load_classifier()
    path = args.output / f"{MODEL_NAME}.aimodel"
    asset = convert(model, path)
    (args.output / "labels.json").write_text(json.dumps(CLASSES, indent=2) + "\n")
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    print(f"saved {path} ({size / 1024:.0f} KB)")
    verify(asset, model)
    if args.fixtures:
        write_fixtures(model, args.fixtures)


if __name__ == "__main__":
    main()
