"""Use case: download the training data."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..domain.labels import LABELS
from ..infrastructure.quickdraw import download_bitmaps


def prepare_data() -> Iterator[Path]:
    """Yield each label's file as soon as it is ready."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        yield from pool.map(download_bitmaps, LABELS)
