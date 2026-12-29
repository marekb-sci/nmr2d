"""Explore a common lag in nominally linear ramps, using fitted signal only."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar


def response(t, tau):
    """Unit-height ramp filtered by a first-order response in indirect increments."""
    if tau == 0:
        return t / t[-1]
    rise = t + tau * np.expm1(-t / tau)
    return rise / rise[-1]


def fit_lag(paths, observed):
    """Estimate a shared shape, allowing any overall shift and either direction."""
    observed = np.asarray(observed, dtype=bool)
    if len(paths) < 8 or observed.sum() < 8:
        return 0.0
    curves = np.asarray(paths)[:, observed]
    shift = curves[:, -1] - curves[:, 0]
    moving = np.abs(shift) > 1e-8
    if moving.sum() < 8:
        return 0.0
    normalized = (curves[moving] - curves[moving, :1]) / shift[moving, None]
    typical = np.median(normalized, axis=0)
    t = np.arange(len(observed), dtype=float)

    def loss(tau):
        g = response(t, tau)[observed]
        design = np.column_stack((g, np.ones_like(g)))
        coeffs = np.linalg.lstsq(design, typical, rcond=None)[0]
        return np.linalg.norm(design @ coeffs - typical)

    optimum = minimize_scalar(loss, method="bounded", bounds=(0, t[-1] / 4))
    if optimum.x < 1 or optimum.fun >= 0.75 * loss(0):
        return 0.0
    return float(optimum.x)


def infer_lag(result):
    if result.schedule.kind != "linear":
        return 0.0
    observed = np.any(result.spectrum.signal, axis=1)
    if observed.sum() < 8:
        return 0.0
    first, last = np.flatnonzero(observed)[[0, -1]]
    paths = []
    for peak in result.peaks:
        if peak.neural_score <= 0.5:
            continue
        x = peak.trace.x
        noise = max(1.0, peak.relative_noise * peak.trace.height.mean())
        if peak.strength < 40 * noise:
            continue
        if abs(x[last] - x[first]) * result.spectrum.h_step >= 0.035:
            paths.append(x)
    return fit_lag(paths, observed)


def refit(result, spectrum):
    """Refit at most once, using the same input including any masked rows."""
    from nmr_tracks import estimate

    tau = infer_lag(result)
    if not tau:
        return result
    fraction = response(np.arange(len(spectrum.signal)), tau)
    adjusted = estimate(spectrum, fraction=fraction, **result.fit_options)
    # Export the acquisition protocol alongside the refined fractions.
    # In this benchmark every fold starts again from the nominal protocol.
    adjusted.schedule = replace(adjusted.schedule, kind=result.schedule.kind)
    return adjusted
