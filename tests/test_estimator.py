"""Synthetic data generated independently of the optimizer and peak search."""

import numpy as np
import pytest

from nmr_learning.matching import match_starts
from nmr_tracks import Spectrum, estimate
from nmr_tracks.validation import validate_signal


def simulate(kind, length, delay=0.5):
    j = np.arange(length)
    t = j / (length - 1)
    g = t
    if kind != "linear":
        g = 1 - np.exp(-((t / 0.16) ** 1.4))
        if kind == "cycle":
            g *= np.exp(-((np.maximum(t - 0.57, 0) / 0.145) ** 1.5))
        g /= g.max()

    # Two lines cross on the 1H axis. The last moves in the opposite direction.
    peaks = [
        (45, 34, 120, 120.32, 26),
        (73, 57, 119, 118.82, 18),
        (63, 60, 114, 114.30, 36),
        (112, 104, 121, 121.05, 25),
        (142, 131, 112, 111.62, 13),
        (180, 173, 118, 117.85, 29),
        (176, 171, 122, 121.82, 18),
        (250, 252, 116, 115.91, 22),
    ]
    rng = np.random.default_rng(42)
    shape = (length, 300)
    signal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    truth = []
    for x0, x1, n0, n1, height in peaks:
        phase = 2 * np.pi * (j + delay) * (n0 - 117 + g * (n1 - n0)) / 35
        x = x0 + g * (x1 - x0)
        width = 1.6 + g * rng.uniform(-0.3, 0.3)
        offset = (np.arange(300) - x[:, None]) / width[:, None]
        amplitude = height * np.exp(-t * rng.uniform(0.25, 1.1))
        signal += (amplitude * np.exp(1j * phase))[:, None] / (1 + offset**2)
        truth.append([10 - x0 * 0.008, n0, 10 - x1 * 0.008, n1])
    s = Spectrum(signal, 10, 0.008, 117, 35 / length, 2150, delay)
    return s, np.array(truth), g


@pytest.mark.parametrize("kind", ["linear", "exponential", "cycle"])
@pytest.mark.parametrize("n,delay", [(64, 0.5), (128, 0)])
def test_recovers_both_dimensions(kind, n, delay):
    s, truth, g = simulate(kind, n, delay)
    result = estimate(s, kind)
    actual = result.endpoints()
    assert len(actual) == len(truth)
    scale = np.array([0.005, 0.09, 0.005, 0.03])
    row, col, _ = match_starts(truth[:, :2], actual[:, :2])
    assert len(row) == len(truth)
    assert np.all(abs(actual[col] - truth[row]) < scale)
    assert np.max(abs(g - result.schedule.fraction)) < 0.09
    path = result.coordinates()[col]
    assert path.shape == (len(truth), n, 2)
    np.testing.assert_allclose(path[:, 0], actual[col, :2])
    if kind == "cycle":
        np.testing.assert_allclose(path[:, -1, 0], truth[row, 0], atol=0.01)


@pytest.mark.parametrize("start,hot", [(0, 1), (0.1, 0.9)])
def test_signal_holdout_with_supplied_schedule(start, hot):
    s, _, g = simulate("linear", 64)
    result = estimate(s, fraction=start + (hot - start) * g)
    check = validate_signal(s, result, folds=3)
    assert check.moving_score > 0.88
    assert check.moving_score > check.h_only_score > check.stationary_score
    assert check.deviations.shape == (len(result.peaks), 6)
    np.testing.assert_array_equal(check.fraction_rms, 0)
    np.testing.assert_allclose(check.trajectory_rms[:, 0], check.deviations[:, :2])
    np.testing.assert_allclose(check.trajectory_rms[:, -1], check.deviations[:, 2:4])
    assert np.median(check.recovery) == 1


def test_noise_only():
    rng = np.random.default_rng(7)
    noise = rng.normal(size=(64, 200)) + 1j * rng.normal(size=(64, 200))
    result = estimate(Spectrum(noise, 10, 0.008, 117, 0.5, 2100, 0))
    assert result.coordinates().shape == (0, 64, 2)
    assert not result.peaks


def test_fixed_n_and_stationary_comparators():
    s, _, _ = simulate("linear", 64)
    h_only = estimate(s, fixed_n=True).endpoints()
    both_fixed = estimate(s, "stationary").coordinates()
    assert len(h_only) and len(both_fixed)
    np.testing.assert_allclose(h_only[:, 1], h_only[:, 3])
    np.testing.assert_allclose(np.diff(both_fixed, axis=1), 0)


def test_hidden_values_cannot_influence_fits():
    from dataclasses import replace

    from nmr_tracks.validation import _predict, _splits

    s, _, _ = simulate("exponential", 64)
    masks = list(_splits(64, 5))
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(64))
    mask = masks[0]
    z = s.signal.copy()
    z[mask] *= 1e5j
    predicted, positions = _predict(s, mask, "exponential", {})
    altered, moved = _predict(replace(s, signal=z), mask, "exponential", {})
    assert np.linalg.norm(predicted) > 0
    np.testing.assert_array_equal(predicted, altered)
    np.testing.assert_array_equal(positions.coordinates(), moved.coordinates())


def test_missing_increments_are_predicted_and_excluded_from_scores():
    s, _, _ = simulate("linear", 64)
    s.signal[::4] = 0
    result = estimate(s)
    assert np.linalg.norm(result.prediction[::4]) > 0
    check = validate_signal(s, result, folds=2)
    assert check.moving_score > 0.85
    assert check.trajectory_rms.shape == result.coordinates().shape
