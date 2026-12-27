import asyncio
import io
import json

import numpy as np
import pytest
import torch

from doodle.application.publish_model import UnfaithfulModelError, publish_model
from doodle.application.train_classifier import augment
from doodle.domain.contract import INPUT_SHAPE, TOLERANCE, is_faithful
from doodle.domain.labels import LABELS
from doodle.domain.splits import SPLITS, TOTAL_PER_LABEL
from doodle.infrastructure import quickdraw
from doodle.infrastructure.coreai import convert, run_coreai
from doodle.infrastructure.network import DoodleNet, ProbabilityModel


def test_npy_header_offset_points_at_the_first_row():
    rows = np.arange(2 * 784, dtype=np.uint8).reshape(2, 784)
    stream = io.BytesIO()
    np.save(stream, rows)
    shape, offset = quickdraw.parse_npy_header(stream.getvalue())
    assert shape == (2, 784)
    assert stream.getvalue()[offset:] == rows.tobytes()


def test_npy_header_rejects_other_dtypes():
    stream = io.BytesIO()
    np.save(stream, np.zeros((2, 784), dtype=np.float32))
    with pytest.raises(ValueError):
        quickdraw.parse_npy_header(stream.getvalue())


def test_splits_do_not_overlap():
    rows = [i for split in SPLITS.values() for i in range(split.start, split.stop)]
    assert sorted(rows) == list(range(TOTAL_PER_LABEL))


def test_to_images_scales_to_unit_range():
    images = quickdraw.to_images(np.array([[0] * 783 + [255]], dtype=np.uint8))
    assert images.shape == (1, 1, 28, 28)
    assert images[0, 0, 0, 0] == 0 and images[0, 0, 27, 27] == 1


def test_outdated_data_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(quickdraw, "DATA_DIR", tmp_path)
    np.save(tmp_path / "cat.npy", np.zeros((100, 784), dtype=np.uint8))
    with pytest.raises(ValueError, match="doodle-data"):
        quickdraw.load_bitmaps("cat", "test")


def test_augment_keeps_shape_and_range():
    images = augment(torch.rand(8, 1, 28, 28))
    assert images.shape == (8, 1, 28, 28)
    assert images.min() >= 0 and images.max() <= 1 + 1e-5


def test_converted_model_matches_pytorch(tmp_path):
    """Needs no dataset or checkpoint: random weights exercise the same graph."""
    torch.manual_seed(0)
    model = ProbabilityModel(DoodleNet()).eval()
    images = torch.rand(3, 1, 28, 28)
    asset = convert(model, tmp_path / "model.aimodel")
    actual = asyncio.run(run_coreai(asset, images))
    with torch.no_grad():
        expected = model(images).numpy()
    assert actual.shape == (3, len(LABELS))
    np.testing.assert_allclose(actual, expected, atol=1e-3)
    np.testing.assert_allclose(actual.sum(axis=1), 1, atol=1e-3)


@pytest.mark.parametrize(
    ("difference", "faithful"),
    [(0.0, True), (TOLERANCE, True), (TOLERANCE * 2, False), (float("nan"), False)],
)
def test_is_faithful(difference, faithful):
    assert is_faithful(difference) is faithful


def test_publish_replaces_the_previous_model(tmp_path):
    model = ProbabilityModel(DoodleNet()).eval()
    images, targets = torch.rand(INPUT_SHAPE), torch.zeros(1, dtype=torch.long)
    for _ in range(2):
        publish_model(model, images, targets, tmp_path)
    assert json.loads((tmp_path / "labels.json").read_text()) == LABELS
    assert (tmp_path / "DoodleClassifier.aimodel" / "metadata.json").exists()


def test_unfaithful_model_is_not_published(tmp_path, monkeypatch):
    async def broken(asset, images):
        return np.full((len(images), len(LABELS)), np.nan, dtype=np.float32)

    monkeypatch.setattr("doodle.application.publish_model.run_coreai", broken)
    (tmp_path / "labels.json").write_text("previous")
    model = ProbabilityModel(DoodleNet()).eval()
    with pytest.raises(UnfaithfulModelError):
        publish_model(model, torch.rand(INPUT_SHAPE), torch.zeros(1, dtype=torch.long), tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["labels.json"]
    assert (tmp_path / "labels.json").read_text() == "previous"
