"""Audit the downloaded temporal network and its inference conventions."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from local_data import detector, requires

from nmr_tracks.neural import _sample_windows

ROOT = Path("learning/temporal")
WEIGHTS = ROOT / "trajectory.npz"


@requires(ROOT / "SHA256SUMS")
def test_colab_checkpoint():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest
    with np.load(WEIGHTS, allow_pickle=False) as data:
        assert data["trajectory_version"] == 1
        assert all(np.isfinite(data[name]).all() for name in data.files)
    with (ROOT / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    report = json.loads((ROOT / "metrics.json").read_text())
    assert (
        len({report[f"{split}_seed"] for split in ("train", "validation", "test")}) == 3
    )
    assert int(history[-1]["step"]) == report["steps"]
    best = min(history, key=lambda row: float(row["loss"]))
    assert int(best["step"]) == report["validation"]["step"]
    assert float(best["loss"]) == report["validation"]["loss"]
    assert report["test"]["tracks"] == 4096
    for category in ("test_by_profile", "test_by_height"):
        counts = [v["tracks"] for v in report[category].values()]
        rates = [v["complete_rate"] for v in report[category].values()]
        assert sum(counts) == report["test"]["tracks"]
        assert np.average(rates, weights=counts) == pytest.approx(
            report["test"]["complete_rate"]
        )


def test_subpixel_windows_do_not_wrap():
    data = np.array([[1, 2, 4, 8], [2, 4, 6, 8]], dtype=complex)
    got = _sample_windows(data, np.array([0.5, 3]), 1)
    np.testing.assert_array_equal(got, [[0, 1.5, 3], [6, 8, 0]])


@pytest.mark.parametrize("n", [64, 128])
@requires(WEIGHTS)
def test_simulated_series_and_inference(n):
    torch = pytest.importorskip("torch")
    from nmr_learning.sequence import CHANNELS, load, objective
    from nmr_learning.sequence_data import ENVELOPES, SeriesSimulator

    # This checkpoint audit requires the six original stress envelopes.
    sample = SeriesSimulator("cpu", 177, simulation="legacy").sample(48, n)
    assert sample.inputs.shape == (48, 2 * CHANNELS + 5, n)
    assert sample.targets.shape == (48, 3, n)
    assert set(sample.envelope.tolist()) == set(range(len(ENVELOPES)))
    assert (~sample.observed).any()
    masked = sample.inputs[:, : 2 * CHANNELS].transpose(1, 2)[~sample.observed]
    assert torch.count_nonzero(masked) == 0
    assert torch.equal(sample.observed, sample.inputs[:, -3].bool())
    assert torch.isfinite(sample.targets).all()
    network = load(WEIGHTS)
    assert not network.training
    with torch.inference_mode():
        estimate = network(sample.inputs)
        assert estimate.shape == sample.targets.shape
        assert objective(estimate, sample.targets) < objective(
            torch.zeros_like(estimate), sample.targets
        )
        assert objective(sample.targets, sample.targets) == 0


@detector
def test_wrong_checkpoint_kind_is_reported():
    pytest.importorskip("torch")
    from nmr_tracks.neural import _read_temporal

    with pytest.raises(ValueError, match="Invalid trajectory network"):
        _read_temporal(Path("learning/detector.npz"), 0)
