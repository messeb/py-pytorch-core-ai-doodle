"""Google's Quick, Draw! dataset (CC BY 4.0).

The full bitmap files are ~100 MB per label. Rows are stored back to back, so an
HTTP range request fetches just the first few thousand drawings of each label.
"""

import io
import json
import os
import urllib.request
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
from torch.utils.data import TensorDataset

from ..domain.contract import IMAGE_SIZE
from ..domain.labels import LABELS
from ..domain.splits import SPLITS, TOTAL_PER_LABEL
from .paths import DATA_DIR

BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full"
PIXELS = IMAGE_SIZE * IMAGE_SIZE


def _fetch_range(url: str, start: int, end: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise RuntimeError(f"server ignored the range request for {url}")
        return response.read()


def parse_npy_header(blob: bytes) -> tuple[tuple[int, ...], int]:
    """Return (shape, offset of the first data byte) of a uint8 .npy file."""
    stream = io.BytesIO(blob)
    version = np.lib.format.read_magic(stream)
    read = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }[version]
    shape, fortran, dtype = read(stream)
    if fortran or dtype != np.uint8:
        raise ValueError(f"unexpected layout: fortran={fortran}, dtype={dtype}")
    return shape, stream.tell()


def bitmap_path(label: str) -> Path:
    return DATA_DIR / f"{label}.npy"


def download_bitmaps(label: str, count: int = TOTAL_PER_LABEL) -> Path:
    path = bitmap_path(label)
    if path.exists() and np.load(path, mmap_mode="r").shape == (count, PIXELS):
        return path
    url = f"{BASE_URL}/numpy_bitmap/{quote(label)}.npy"
    shape, offset = parse_npy_header(_fetch_range(url, 0, 1024))
    if shape[0] < count:
        raise ValueError(f"{label} only has {shape[0]} drawings, need {count}")
    body = _fetch_range(url, offset, offset + count * PIXELS)
    bitmaps = np.frombuffer(body, dtype=np.uint8).reshape(count, PIXELS)

    # Rename at the end, so an interrupted download never looks like a finished one.
    path.parent.mkdir(exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as file:
        np.save(file, bitmaps)
    os.replace(partial, path)
    return path


def load_bitmaps(label: str, split: str) -> np.ndarray:
    path = bitmap_path(label)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run `uv run doodle-data` first")
    bitmaps = np.load(path, mmap_mode="r")
    if bitmaps.shape != (TOTAL_PER_LABEL, PIXELS):
        raise ValueError(f"{path} has shape {bitmaps.shape}, run `uv run doodle-data` again")
    return bitmaps[SPLITS[split]]


def download_strokes(label: str, start: int, count: int) -> list[list]:
    """Stream the vector version of drawings [start, start + count).

    The vector files list drawings in the same order as the bitmap files.
    """
    url = f"{BASE_URL}/simplified/{quote(label)}.ndjson"
    drawings = []
    with urllib.request.urlopen(url, timeout=60) as response:
        for index, line in enumerate(response):
            if index >= start + count:
                break
            if index >= start:
                drawings.append(json.loads(line)["drawing"])
    return drawings


def to_images(bitmaps: np.ndarray) -> torch.Tensor:
    """uint8 bitmaps (N, 784) -> model input (N, 1, 28, 28) with ink = 1, paper = 0."""
    images = torch.from_numpy(np.array(bitmaps)).float() / 255
    return images.view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)


def load_split(split: str) -> TensorDataset:
    """All images of a split with their label indices."""
    images, label_indices = [], []
    for label_index, label in enumerate(LABELS):
        bitmaps = load_bitmaps(label, split)
        images.append(to_images(bitmaps))
        label_indices.append(torch.full((len(bitmaps),), label_index))
    return TensorDataset(torch.cat(images), torch.cat(label_indices))
