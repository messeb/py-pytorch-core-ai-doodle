"""Download a slice of Google's Quick, Draw! dataset (CC BY 4.0).

The full bitmap files are ~100 MB per class. Rows are stored back to back, so an
HTTP range request fetches just the first few thousand drawings of each class.
"""

import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
from torch.utils.data import TensorDataset

from .config import (
    CLASSES,
    DATA_DIR,
    IMAGE_SIZE,
    TOTAL_PER_CLASS,
    TRAIN_PER_CLASS,
    VAL_PER_CLASS,
)

BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full"
PIXELS = IMAGE_SIZE * IMAGE_SIZE

SPLITS = {
    "train": slice(0, TRAIN_PER_CLASS),
    "val": slice(TRAIN_PER_CLASS, TRAIN_PER_CLASS + VAL_PER_CLASS),
    "test": slice(TRAIN_PER_CLASS + VAL_PER_CLASS, TOTAL_PER_CLASS),
}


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


def download_class(name: str, count: int = TOTAL_PER_CLASS) -> Path:
    path = DATA_DIR / f"{name}.npy"
    if path.exists() and np.load(path, mmap_mode="r").shape == (count, PIXELS):
        return path
    url = f"{BASE_URL}/numpy_bitmap/{quote(name)}.npy"
    shape, offset = parse_npy_header(_fetch_range(url, 0, 1024))
    if shape[0] < count:
        raise ValueError(f"{name} only has {shape[0]} drawings, need {count}")
    body = _fetch_range(url, offset, offset + count * PIXELS)
    np.save(path, np.frombuffer(body, dtype=np.uint8).reshape(count, PIXELS))
    return path


def download_strokes(name: str, start: int, count: int) -> list[list]:
    """Stream the vector version of drawings [start, start + count).

    The vector files list drawings in the same order as the bitmap files.
    """
    url = f"{BASE_URL}/simplified/{quote(name)}.ndjson"
    drawings = []
    with urllib.request.urlopen(url, timeout=60) as response:
        for index, line in enumerate(response):
            if index >= start + count:
                break
            if index >= start:
                drawings.append(json.loads(line)["drawing"])
    return drawings


def to_tensor(bitmaps: np.ndarray) -> torch.Tensor:
    """uint8 (N, 784) -> float (N, 1, 28, 28) in [0, 1]; ink is 1, paper is 0."""
    images = torch.from_numpy(np.array(bitmaps)).float() / 255
    return images.view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)


def load_split(split: str) -> TensorDataset:
    images, labels = [], []
    for label, name in enumerate(CLASSES):
        path = DATA_DIR / f"{name}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing, run `uv run doodle-data` first")
        rows = np.load(path, mmap_mode="r")[SPLITS[split]]
        images.append(to_tensor(rows))
        labels.append(torch.full((len(rows),), label))
    return TensorDataset(torch.cat(images), torch.cat(labels))


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path in pool.map(download_class, CLASSES):
            print(f"ready: {path.name}")


if __name__ == "__main__":
    main()
