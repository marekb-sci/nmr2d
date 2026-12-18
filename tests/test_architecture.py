"""Ablate information and width independently, including after an export."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nmr_learning import network, sequence  # noqa: E402
from nmr_learning.features import Acquisition, channel_mask, project  # noqa: E402
from nmr_learning.sequence_data import SeriesSimulator  # noqa: E402
from nmr_learning.synthetic import Simulator  # noqa: E402


def parameters(model):
    return sum(x.numel() for x in model.parameters())


@pytest.mark.parametrize(
    ("stream", "model", "fields"),
    [
        (Simulator, network.Detector, ("signal", "labels")),
        (SeriesSimulator, sequence.TrajectoryNet, ("inputs", "targets")),
    ],
)
def test_network_size_does_not_change_the_synthetic_stream(stream, model, fields):
    def samples(width):
        torch.manual_seed(121)
        simulator = stream("cpu", 121)
        model(width)  # Different layer sizes advance the global RNG differently.
        return [simulator.sample(8, n) for n in (64, 128)]

    with torch.random.fork_rng(devices=[]):
        for a, b in zip(samples(32), samples(64), strict=True):
            for field in fields:
                assert torch.equal(getattr(a, field), getattr(b, field))


def test_channels_follow_the_documented_complex_projection():
    """Evaluate one detector cell by direct interpolation and summation."""
    rng = np.random.default_rng(42)
    n, width = 64, 40
    data = rng.standard_normal((n, width)) + 1j * rng.standard_normal((n, width))
    fraction = np.linspace(0, 1, n) ** 1.4
    seen = np.arange(n) % 5 != 3
    scan = Acquisition(
        torch.tensor(fraction[None], dtype=torch.float32),
        torch.tensor([1.5]),
        torch.tensor([0.5]),
        torch.tensor([0.4]),
        torch.tensor(seen[None]),
    )
    x, frequency = 20, 1.5
    grid = project(torch.tensor(data[None], dtype=torch.complex64), scan)
    cell = grid[0, :, n + int(2 * frequency), x].numpy()
    real, imag = np.sinh(3 * cell[:70]).reshape(2, 5, 7)

    phase = 2 * np.pi * (np.arange(n) + 0.5) / n
    weights = seen * np.exp(-np.arange(n) / n)
    weights[0] /= 4
    gh = np.average(fraction, weights=weights)
    gn = np.average(fraction, weights=weights * phase**2)
    h = fraction - gh
    v = phase * (fraction - gn)
    leverage = np.max(np.abs(v))
    spacing = min(0.55 / 0.4, 2.2 / leverage)
    chirp = np.exp(1j * spacing * v)
    probes = [np.ones(n), h, v, chirp, chirp.conj()]
    for j, trial in enumerate(1.5 + np.arange(-12, 13, 4)):
        trace = np.array(
            [
                np.interp(x + offset * trial, np.arange(width), line)
                for offset, line in zip(h, data, strict=True)
            ]
        )
        demodulated = trace * np.exp(-1j * frequency * phase)
        expected = [
            np.sum(weights * b * demodulated) / np.sum(np.abs(weights * b))
            for b in probes
        ]
        np.testing.assert_allclose(real[:, j] + 1j * imag[:, j], expected, atol=2e-6)
    metadata = [
        gh,
        gn,
        1.5 / 12,
        0.4,
        leverage / 2,
        spacing,
        0.5,
        seen.mean(),
        np.abs(h).mean(),
        np.abs(v).mean(),
    ]
    np.testing.assert_allclose(cell[70:], metadata, atol=2e-6)


@pytest.mark.parametrize(
    ("features", "columns"),
    [
        ("no-moments", [*range(7, 21), *range(42, 56)]),
        ("no-chirps", [*range(21, 35), *range(56, 70)]),
        ("no-metadata", list(range(70, 80))),
    ],
)
def test_feature_studies_are_blind_to_exactly_the_removed_channels(
    tmp_path, features, columns
):
    detector = network.Detector(32, features).eval()
    assert parameters(detector) == parameters(network.Detector(32))
    assert parameters(detector) < parameters(network.Detector(64))
    assert channel_mask("full") is None
    mask = channel_mask(features)
    assert torch.where(mask.flatten() == 0)[0].tolist() == columns
    x = torch.randn(2, 80, 8, 7)
    changed = x.clone()
    changed[:, columns] += 100
    with torch.no_grad():
        assert torch.equal(detector(x), detector(changed))
    path = tmp_path / "weights.npz"
    network.save_detector(path, detector, 0.44)
    reloaded, cutoff = network.load_detector(path)
    assert reloaded.width == 32 and reloaded.feature_set == features
    assert cutoff == 0.44
    assert torch.equal(reloaded(changed), detector(x))


def test_temporal_width_round_trip_preserves_the_time_grid(tmp_path):
    model = sequence.TrajectoryNet(32).eval()
    assert parameters(model) < parameters(sequence.TrajectoryNet(64))
    path = tmp_path / "temporal.npz"
    sequence.save(path, model)
    loaded = sequence.load(path)
    assert loaded.width == 32
    for length in (64, 128):
        x = torch.randn(2, 2 * sequence.CHANNELS + 5, length)
        y = loaded(x)
        assert y.shape == (2, 3, length)
        assert torch.equal(y, model(x))


@pytest.mark.parametrize("temporal", [False, True])
def test_checkpoint_cannot_misreport_its_width(tmp_path, temporal):
    path = tmp_path / "model.npz"
    if temporal:
        sequence.save(path, sequence.TrajectoryNet(32))
        load = sequence.load
    else:
        network.save_detector(path, network.Detector(32), 0.5)
        load = network.load_detector
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["width"] = 64
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="width"):
        load(path)


def test_invalid_architectures_are_rejected():
    with pytest.raises(ValueError, match="feature set"):
        network.Detector(feature_set="unknown")
    with pytest.raises(ValueError, match="width"):
        network.Detector(0)
    with pytest.raises(ValueError, match="width"):
        sequence.TrajectoryNet(-1)
