"""Verify that shape corrections cannot read withheld rows or shift reported peaks."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.robustness import profiles
from nmr_tracks import Spectrum, estimate
from nmr_tracks.fit import Trace
from nmr_tracks.profiles import basis, interpolate
from nmr_tracks.reconstruct import fitted_signal
from nmr_tracks.spectrum import Calibration


def sample():
    n = 64
    t = np.linspace(0, 1, n)
    shape = 4 * np.pi * t
    x = 26 - 5 * t
    trace = Trace(x, 0.5 + t, 80 - 20 * t)
    col = np.arange(53)[None, :]
    direct = col - trace.x[:, None]
    signal = np.zeros_like(direct, dtype=complex)
    s = Spectrum(signal, 9.0, 0.00782, 117, 35 / n, 2100, 0.5)
    peak = SimpleNamespace(
        params=np.zeros(9), window=slice(0, 53), trace=trace, relative_noise=0.015
    )
    peak.params[7] = 0.05
    phase = s.phase * trace.f + peak.params[7]
    rot = trace.height * np.exp(1j * phase)
    predicted = rot[:, None] / (1 + (direct / 2) ** 2)
    extra = 0.05 * rot[:, None] * np.maximum(0, 1 - abs(abs(direct) - 3))
    mask = np.sin(shape) > 0.9
    signal[:] = predicted + extra
    signal[mask] = 0
    return (
        SimpleNamespace(
            spectrum=s, prediction=predicted, peaks=[peak], calibration=Calibration()
        ),
        mask,
        extra,
    )


@pytest.mark.parametrize("symmetric", [True, False])
def test_moving_shape_is_inferred_from_visible_pairs_only(symmetric):
    r, mask, extra = sample()
    raw = r.spectrum.signal.copy()
    initial = r.peaks[0].trace.x.copy()
    predicted = r.prediction.copy()
    update = profiles.correction(r, [True], symmetric, 0.02)
    error = np.linalg.norm((update - extra)[mask])
    assert error < 0.04 * np.linalg.norm(extra[mask])
    np.testing.assert_array_equal(r.peaks[0].trace.x, initial)
    np.testing.assert_array_equal(r.spectrum.signal, raw)
    np.testing.assert_array_equal(r.prediction, predicted)
    np.testing.assert_array_equal(profiles.correction(r, [False], symmetric, 0.02), 0)
    # Altering the predicted residual at an unobserved index has no effect.
    r.prediction[mask] += 1e5
    np.testing.assert_allclose(
        profiles.correction(r, [True], symmetric, 0.02), update, rtol=0, atol=0
    )


def test_shoulder_basis_is_anchored_and_has_finite_support():
    x = np.arange(-12, 13)
    for symmetric in (False, True):
        columns = basis(x, symmetric)
        np.testing.assert_array_equal(columns[x == 0], 0)
        np.testing.assert_array_equal(columns[abs(x) > 8], 0)
        if symmetric:
            np.testing.assert_array_equal(columns[::-1], columns)


def test_interpolation_is_identical_to_the_fitted_shoulder_basis():
    rng = np.random.default_rng(16)
    offset = rng.uniform(-12, 12, (15, 17))
    for even in (True, False):
        amplitudes = rng.normal(size=8 if even else 16)
        lft, right = (amplitudes[::-1], amplitudes) if even else np.split(amplitudes, 2)
        knots = np.r_[0, lft, 0, right, 0]
        np.testing.assert_allclose(
            interpolate(offset, knots), basis(offset, even) @ amplitudes, atol=1e-14
        )


def test_estimator_and_reconstruction_use_the_same_profile_without_moving_peaks():
    from test_trajectories import single_peak

    scan, _, _, g = single_peak(gaps=True)
    reference = estimate(scan, fraction=g, flexible=True)
    result = estimate(scan, fraction=g, flexible=True, line_correction=0.06)
    assert result.fit_options["line_correction"] == 0.06
    assert len(result.peaks) == 1
    np.testing.assert_array_equal(result.coordinates(), reference.coordinates())
    np.testing.assert_array_equal(result.heights(), reference.heights())
    np.testing.assert_array_equal(result.peaks[0].params, reference.peaks[0].params)
    assert np.max(abs(result.peaks[0].line_correction)) <= 0.15
    assert result.peaks[0].line_correction[9] == 0
    tracks = [{"track": 1}]
    correction = profiles.correction(reference, [True], False, 0.06)
    assert np.linalg.norm(correction) > 0
    np.testing.assert_allclose(
        fitted_signal(result, tracks),
        fitted_signal(reference, tracks) + correction,
        atol=1e-12,
    )
    from nmr_tracks.fit import Model

    model = Model(result.spectrum, result.schedule)
    p = result.peaks[0]
    np.testing.assert_allclose(
        model.render(p), result.prediction[:, p.window], atol=1e-12
    )


def test_invalid_line_correction_never_runs_the_fit():
    scan = sample()[0].spectrum
    with pytest.raises(ValueError, match="curved"):
        estimate(scan, line_correction=0.06)
    for value in (0, -0.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="finite"):
            estimate(scan, flexible=True, line_correction=value)


def test_synthetic_profile_checks_use_development_populations_only():
    from benchmarks.robustness import profile_check, simulate

    allowed = {r[2] for r in simulate.cases("screen")}
    stress = {r["seed"] for r in simulate.cases("stress")}
    cases = list(profile_check.samples())
    assert len(cases) == 40 + 96
    assert {c[0] for c in cases} == {"voigt", "calibrated"}
    for family, case in cases:
        if family == "voigt":
            assert case["seed"] in stress
        else:
            assert case[-1] == "complete" and case[2] in allowed


def test_profile_checks_measure_paired_percent_changes():
    from benchmarks.robustness.profile_check import summarize

    rows = []
    for family, scale, change in (
        ("a", 1, 0.1),
        ("a", 100, -0.02),
        ("b", 50, -0.01),
    ):
        errors = {name: (0.25 - change) * scale for name in profiles.TRIALS}
        rows.append(dict(family=family, original=0.25 * scale, energy=scale, **errors))
    checks = list(summarize(rows))
    assert len(checks) == 2 * len(profiles.TRIALS)
    for check in checks:
        if check["family"] == "a":
            assert check["median_gain_pp"] == pytest.approx(4)
            assert check["improved"] == 1
        else:
            assert check["median_gain_pp"] == pytest.approx(-1)
            assert check["improved"] == 0
