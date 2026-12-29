"""Verify the training renderers against the full finite-FID simulation."""

# ruff: noqa: E402

from pathlib import Path

import numpy as np
import pytest
from local_data import detector

torch = pytest.importorskip("torch")

from benchmarks.generate import simulate
from benchmarks.windows import matched
from nmr_learning import kernels
from nmr_learning.acquisition import draw, protocol
from nmr_learning.metrics import Example, match
from nmr_learning.processing import transform
from nmr_learning.sequence import CHANNELS, N_SCALE, X_SCALE
from nmr_learning.sequence_data import SeriesSimulator
from nmr_learning.stream import scene
from nmr_learning.synthetic import Simulator
from nmr_learning.windows import coarse, temporal_windows


@pytest.mark.parametrize(
    "p",
    [
        protocol("GB3", "exponential", 128, hot_c=45),
        protocol("PDZ", "cycle", 128),
        protocol("GB3", "linear"),
        protocol("GB1", "control"),
    ],
)
def test_oversampled_kernels_and_wings(p):
    pop = draw(p, np.random.default_rng(744))
    expected = transform(pop)
    actual = kernels.combine(*kernels.lines(pop, "cpu")).numpy()
    relative = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert relative < 0.0005
    # Do not silently drop the long tails between the amides and solvent.
    assert np.max(abs(actual[:, 1024:])) > 0.01


@pytest.mark.parametrize("kind", [Simulator, SeriesSimulator])
@pytest.mark.parametrize("n", [64, 128])
def test_gapped_and_complete_streams(kind, n):
    clean = kind("cpu", 37, amplitude="intrinsic", gap_probability=0).sample(29, n)
    gapped = kind("cpu", 37, amplitude="intrinsic", gap_probability=1).sample(29, n)
    repeat = kind("cpu", 37, amplitude="intrinsic", gap_probability=1).sample(29, n)
    if kind is Simulator:
        assert clean.scan.observed.all()
        mask = gapped.scan.observed
        torch.testing.assert_close(gapped.signal, repeat.signal)
        assert not gapped.signal[~mask].any()
    else:
        assert clean.observed.all()
        mask = gapped.observed
        torch.testing.assert_close(gapped.inputs, repeat.inputs)
        torch.testing.assert_close(gapped.targets, repeat.targets)
        assert not gapped.inputs[:, : 2 * CHANNELS].transpose(1, 2)[~mask].any()
        assert torch.isfinite(gapped.targets).all()
        assert torch.equal(gapped.inputs[:, -3].bool(), mask)
    counts = (~mask).sum(1)
    assert torch.all((counts >= n // 10) & (counts <= n // 10 + n // 16))


def test_online_window_labels_recover_subpixel_positions():
    p = protocol("GB1", "exponential", start_c=40)
    sample = scene(p, np.random.default_rng(42), "cpu", "curved", "variable", 0)
    selected = np.array([0, 5, 17, 51, 60])
    x, n, scale = coarse(sample, np.random.default_rng(30))
    batch = temporal_windows(sample, selected, np.random.default_rng(30), "variable")
    dx, dn, log_height = batch.targets.numpy().transpose(1, 0, 2)
    np.testing.assert_allclose(x[selected] + X_SCALE * dx, sample.pop.x[selected])
    np.testing.assert_allclose(
        n[selected] + N_SCALE * dn, sample.pop.path[selected, :, 1]
    )
    np.testing.assert_allclose(
        np.exp(4 * batch.inputs[:, -1, 0].numpy()), scale[selected, 0], rtol=1e-6
    )
    np.testing.assert_allclose(
        np.exp(log_height) * scale[selected], sample.pop.height[selected], rtol=1e-6
    )


@detector
def test_cached_detector_windows_match_unambiguous_truth():
    example = simulate(protocol("GB3", "exponential"), 942)
    data, audit = matched(example, Path("learning/detector.npz"))
    assert audit["kept"] == audit["assigned"] - audit["ambiguous"] - audit["rejected"]
    assert audit["kept"] > 30
    assert len(set(data["candidate"])) == len(set(data["peak"])) == audit["kept"]
    assert data["inputs"].shape == (audit["kept"], 39, 64)
    assert np.isfinite(data["inputs"]).all()
    delta = data["targets"][:, :2].transpose(0, 2, 1) * [
        -data["h_step"] * X_SCALE,
        N_SCALE,
    ]
    np.testing.assert_allclose(
        data["coarse_ppm"] + delta, example.truth.path[data["peak"]], atol=1e-8
    )
    amplitude = np.exp(data["targets"][:, 2]) * data["scale"][:, None]
    np.testing.assert_allclose(amplitude, example.truth.height[data["peak"]], rtol=1e-6)


def test_detector_metrics_use_protocol_pixel_size():
    truth = np.array([[0, 0, 0, 0, 1]])
    candidates = np.array([[2.2, 0, 0, 0, 1, 1]])
    for protein, hits in [("GB3", 1), ("GB1", 0)]:
        p = protocol(protein)
        example = Example(truth, candidates, p.profile, p.pairs, p.n_step, p.h_step)
        assert len(match(example, 0.5)[2]) == hits


@pytest.mark.parametrize(
    "settings",
    [
        dict(simulation="unknown"),
        dict(amplitude="intrinsic", simulation="legacy"),
        dict(gap_probability=-0.1),
        dict(gap_probability=1.1),
    ],
)
def test_invalid_stream_settings(settings):
    with pytest.raises(ValueError):
        Simulator("cpu", 0, **settings)
