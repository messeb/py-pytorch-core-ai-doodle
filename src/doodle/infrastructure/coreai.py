"""Converts PyTorch models to Core AI and runs them."""

from pathlib import Path

import numpy as np
import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import AIModelAssetMetadata, NDArray
from coreai_torch import TorchConverter, get_decomp_table

from ..domain.contract import FUNCTION_NAME, IMAGE_SIZE, INPUT_NAME, INPUT_SHAPE, OUTPUT_NAME
from ..domain.labels import LABELS


def convert(model: torch.nn.Module, path: Path) -> AIModelAsset:
    exported = torch.export.export(model, args=(torch.zeros(INPUT_SHAPE),))
    program = (
        TorchConverter()
        .add_exported_program(
            exported.run_decompositions(get_decomp_table()),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            entrypoint_name=FUNCTION_NAME,
        )
        .to_coreai()
    )
    metadata = AIModelAssetMetadata()
    metadata.author = "doodle-coreai demo"
    metadata.license = "Training data: Quick, Draw! by Google, CC BY 4.0"
    metadata.model_description = (
        f"Classifies a {IMAGE_SIZE}x{IMAGE_SIZE} grayscale doodle (ink = 1, paper = 0) into "
        f"{len(LABELS)} categories: {', '.join(LABELS)}."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    return program.save_asset(path, metadata)


async def run_coreai(asset: AIModelAsset, images: torch.Tensor) -> np.ndarray:
    """Run images one at a time, the way the app does."""
    results = []
    async with asset.executable() as model:
        function = model.load_function(FUNCTION_NAME)
        for image in images:
            batch = np.ascontiguousarray(image.unsqueeze(0).numpy())
            outputs = await function({INPUT_NAME: NDArray(batch)})
            results.append(np.array(outputs[OUTPUT_NAME].numpy()))
    return np.concatenate(results)
