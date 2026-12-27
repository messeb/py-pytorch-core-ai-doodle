import asyncio
import io

import numpy as np
import pytest
import torch

from doodle.config import CLASSES, TOTAL_PER_CLASS
from doodle.data import SPLITS, parse_npy_header, to_tensor
from doodle.export import convert, run_coreai
from doodle.model import DoodleClassifier, DoodleNet
from doodle.train import augment


def test_npy_header_offset_points_at_the_first_row():
    rows = np.arange(2 * 784, dtype=np.uint8).reshape(2, 784)
    stream = io.BytesIO()
    np.save(stream, rows)
    shape, offset = parse_npy_header(stream.getvalue())
    assert shape == (2, 784)
    assert stream.getvalue()[offset:] == rows.tobytes()


def test_npy_header_rejects_other_dtypes():
    stream = io.BytesIO()
    np.save(stream, np.zeros((2, 784), dtype=np.float32))
    with pytest.raises(ValueError):
        parse_npy_header(stream.getvalue())


def test_splits_do_not_overlap():
    rows = [i for split in SPLITS.values() for i in range(split.start, split.stop)]
    assert sorted(rows) == list(range(TOTAL_PER_CLASS))


def test_to_tensor_scales_to_unit_range():
    images = to_tensor(np.array([[0] * 783 + [255]], dtype=np.uint8))
    assert images.shape == (1, 1, 28, 28)
    assert images[0, 0, 0, 0] == 0 and images[0, 0, 27, 27] == 1


def test_augment_keeps_shape_and_range():
    images = augment(torch.rand(8, 1, 28, 28))
    assert images.shape == (8, 1, 28, 28)
    assert images.min() >= 0 and images.max() <= 1 + 1e-5


def test_converted_model_matches_pytorch(tmp_path):
    """Needs no dataset or checkpoint: random weights exercise the same graph."""
    torch.manual_seed(0)
    model = DoodleClassifier(DoodleNet()).eval()
    images = torch.rand(3, 1, 28, 28)
    asset = convert(model, tmp_path / "model.aimodel")
    actual = asyncio.run(run_coreai(asset, images))
    with torch.no_grad():
        expected = model(images).numpy()
    assert actual.shape == (3, len(CLASSES))
    np.testing.assert_allclose(actual, expected, atol=1e-3)
    np.testing.assert_allclose(actual.sum(axis=1), 1, atol=1e-3)
