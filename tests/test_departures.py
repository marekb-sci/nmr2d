"""Check the optional preference for shifts linear in the thermal fraction."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_trajectories import single_peak

from nmr_tracks import estimate
from nmr_tracks.curves import CurveModel, departure_penalty
from nmr_tracks.fit import Model
from nmr_tracks.temperature import infer_schedule


@pytest.mark.parametrize("cycle", [False, True])
def test_penalty_charges_only_the_non_linear_component(cycle):
    scan, _, _, g = single_peak(cycle=cycle)
    model = Model(scan, infer_schedule(scan.signal, fraction=g))
    curves = CurveModel(model)
    basis = curves.position
    k = basis.shape[1]
    penalty = departure_penalty(basis, model.mix)
    np.testing.assert_allclose(penalty @ np.ones(k), 0, atol=1e-14)
    rng = np.random.default_rng(42)
    correction = rng.normal(size=k)
    path = model.mix @ np.array([3, -12]) + basis @ correction
    line = model.mix @ np.linalg.lstsq(model.mix, path, rcond=None)[0]
    assert correction @ penalty @ correction == pytest.approx(
        k * np.mean((path - line) ** 2)
    )
    if not cycle:
        coefficients = np.linalg.lstsq(basis, g, rcond=None)[0]
        np.testing.assert_allclose(penalty @ coefficients, 0, atol=1e-14)


def test_separate_proton_and_nitrogen_precisions_keep_the_old_linear_term():
    scan, _, _, g = single_peak()
    model = Model(scan, infer_schedule(scan.signal, fraction=g))
    base = CurveModel(model)
    h, n = 0.002, 0.015
    h_fit = CurveModel(model, departure_ppm=(h, 0))
    n_fit = CurveModel(model, departure_ppm=(0, n))
    penalty = departure_penalty(base.position, model.mix)
    k = len(penalty)
    np.testing.assert_array_equal(n_fit.real_prior, base.real_prior)
    assert h_fit.n_departure is None
    diff = h_fit.real_prior - base.real_prior
    np.testing.assert_allclose(
        diff[:k, :k], penalty * (scan.h_step / h) ** 2, atol=1e-12
    )
    np.testing.assert_array_equal(diff[k:], 0)
    peak = model.new_peak(
        SimpleNamespace(x0=81, x1=69, f0=1.5, f1=2, height=25, neural_score=0.9)
    )
    peak.proposal = SimpleNamespace(
        x=model.mix @ peak.params[:2],
        f=1.5 + 0.5 * g + 0.1 * np.sin(5 * g),
        height=np.full(len(g), 20.0),
    )
    reference = base.start(peak, scan.signal)
    current = n_fit.start(peak, scan.signal)
    assert np.linalg.norm(current.phase_center) > 0
    np.testing.assert_allclose(
        current.n_prior @ current.phase_center,
        reference.n_prior @ reference.phase_center,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        (current.n_prior - reference.n_prior)[:k, :k], penalty / n**2, atol=1e-10
    )


@pytest.mark.parametrize("scales", [(0.01,), (0.02, -1), (np.nan, 0.1)])
def test_invalid_scales(scales):
    scan, _, _, g = single_peak()
    model = Model(scan, infer_schedule(scan.signal, fraction=g))
    with pytest.raises(ValueError, match="nonnegative"):
        CurveModel(model, departure_ppm=scales)
    with pytest.raises(ValueError, match="curved"):
        estimate(scan, departure_ppm=scales)


def test_zero_scales_leave_the_fit_unchanged_and_positive_scales_preserve_bends():
    scan, truth, _, g = single_peak(gaps=True)
    reference = estimate(scan, fraction=g, flexible=True)
    disabled = estimate(scan, fraction=g, flexible=True, departure_ppm=(0, 0))
    np.testing.assert_array_equal(reference.prediction, disabled.prediction)
    np.testing.assert_array_equal(reference.coordinates(), disabled.coordinates())
    current = estimate(scan, fraction=g, flexible=True, departure_ppm=(0.003, 0.025))
    assert current.fit_options["departure_ppm"] == (0.003, 0.025)
    assert len(current.peaks) == 1
    error = np.sqrt(np.mean((current.coordinates()[0] - truth) ** 2, axis=0))
    assert error[0] < 0.002 and error[1] < 0.04


def test_adaptation_uses_first_fit_only_and_releases_individual_curves(monkeypatch):
    s, _, _, g = single_peak(gaps=True)
    model = Model(s, infer_schedule(s.signal, fraction=g))
    settings = dict(departure_ppm=(0.002, 0.0075), adaptive_departure=True)
    fit = CurveModel(model, **settings)
    residual = s.signal.copy()
    seed = SimpleNamespace(x0=81, x1=69, f0=1.5, f1=2, height=25, neural_score=0.9)
    peaks = [model.new_peak(seed) for _ in range(11)]
    values = dict.fromkeys(peaks, 0.0)
    values[peaks[0]] = 1.0
    values[peaks[1]] = 0.5
    monkeypatch.setattr(fit, "evidence", lambda peak, residual: values[peak])
    fit.fit(peaks, residual, 0)
    assert fit.scan_evidence == pytest.approx(0.5)
    assert fit.states[peaks[0]].departure_weight == 0
    assert fit.states[peaks[2]].departure_weight == pytest.approx(0.25)
    original = CurveModel(model).start(peaks[0], residual, 1)
    np.testing.assert_array_equal(fit.states[peaks[0]].n_prior, original.n_prior)
    latest = model.new_peak(seed)
    values[latest] = 0.75
    fit.fit([*peaks, latest], residual, 0)
    assert fit.scan_evidence == pytest.approx(0.5)
    assert fit.states[latest].departure_weight == pytest.approx(0.0625)


def test_adaptation_refits_and_preserves_signal_when_curvature_is_clear(monkeypatch):
    s, _, _, g = single_peak(gaps=True)
    fit = dict(fraction=g, flexible=True)
    with pytest.raises(ValueError, match="requires departure"):
        estimate(s, **fit, adaptive_departure=True)
    monkeypatch.setattr(CurveModel, "evidence", lambda *args: 1.0)
    original = estimate(s, **fit)
    adaptive = estimate(
        s, **fit, departure_ppm=(0.001, 0.0075), adaptive_departure=True
    )
    assert adaptive.fit_options["adaptive_departure"]
    np.testing.assert_array_equal(original.coordinates(), adaptive.coordinates())
    np.testing.assert_array_equal(original.prediction, adaptive.prediction)
