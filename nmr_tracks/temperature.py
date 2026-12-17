"""Estimate a common heating schedule using only the proton envelopes."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Schedule:
    fraction: np.ndarray
    shift: float  # typical displacement in direct-axis pixels, signed
    envelope: np.ndarray
    residual: float
    kind: str


def envelope_shift(signal):
    """Integrate robust, local cross-correlations of nearby 1H traces.

    The indirect phase rotates every row. Magnitudes still contain the moving
    direct peaks. Nearby rows share most of their line pattern, even when
    different peaks move by quite different amounts over the full scan.
    """
    traces = gaussian_filter1d(np.abs(signal) ** 0.7, 1, axis=1)
    traces -= gaussian_filter1d(traces, 10, axis=1)
    norms = np.linalg.norm(traces, axis=1, keepdims=True)
    traces /= np.maximum(norms, 1e-12)

    index = np.arange(len(traces))
    separation = index[:, None] - index
    i, j = np.where((separation > 0) & (separation <= 6))
    lags = np.arange(-12, 13)
    # Pad the traces so the shift cannot wrap a peak across the window.
    previous = np.pad(traces[j], ((0, 0), (12, 12)))
    current = traces[i]
    corr = np.array(
        [
            np.einsum(
                "ij,ij->i", current, previous[:, 12 - k : 12 - k + traces.shape[1]]
            )
            for k in lags
        ]
    )
    row = np.arange(len(i))
    best = corr.argmax(axis=0).clip(1, len(lags) - 2)
    peak = corr[best, row]
    before, after = corr[best - 1, row], corr[best + 1, row]
    correction = 0.5 * (after - before) / np.maximum(2 * peak - before - after, 1e-8)
    displacements = lags[best] + correction.clip(-1, 1)

    # Solve s[i] - s[j] = displacement. Downweight inconsistent pairs.
    difference = (np.eye(len(index))[i] - np.eye(len(index))[j])[:, 1:]
    quality = np.maximum(peak, 0.01) ** 2
    weights = quality
    for _ in range(4):
        shift = np.linalg.lstsq(
            difference * weights[:, None], displacements * weights, rcond=None
        )[0]
        error = difference @ shift - displacements
        weights = quality / np.sqrt(1 + (error / 0.35) ** 2)
    return np.r_[0.0, shift]


def _rise(t, tau, shape, lag):
    return -np.expm1(-((np.maximum(t - lag, 0) / tau) ** shape))


def _exponential(observed, cycle):
    """Fit a delayed stretched exponential and optionally a cooling leg."""
    t = np.linspace(0, 1, len(observed))
    scale = (
        np.median(observed[(t > 0.4) & (t < 0.6)])
        if cycle
        else np.median(observed[t > 0.8])
    )
    if abs(scale) < 0.5:
        raise ValueError("Too little common displacement to infer the heating schedule")

    def curve(p):
        rise = _rise(t, *p[2:5])
        if cycle:
            rise *= 1 - _rise(t, *p[5:8])
        return rise / max(rise.max(), 1e-10)

    def residual(p):
        return p[0] + p[1] * curve(p) - observed

    initial = [0, scale, 0.15, 1.4, 0.01]
    lower = [-1.0, -np.inf, 0.01, 0.6, 0]
    upper = [1.0, np.inf, 2, 3.5, 0.20]
    if cycle:
        initial += [0.18, 1.5, 0.52]
        lower += [0.02, 0.6, 0.35]
        upper += [1, 3.5, 0.80]
    fit = least_squares(
        residual, initial, bounds=(lower, upper), loss="soft_l1", f_scale=0.15
    )
    return curve(fit.x)


def _schedule(observed, fraction, kind):
    design = np.column_stack((fraction, np.ones(len(observed))))
    shift, offset = np.linalg.lstsq(design, observed, rcond=None)[0]
    rms = np.sqrt(np.mean((observed - shift * fraction - offset) ** 2))
    return Schedule(fraction, float(shift), observed, float(rms), kind)


def _automatic(observed):
    """Prefer a simple ramp unless the common motion clearly supports a transient."""
    best = _schedule(observed, np.linspace(0, 1, len(observed)), "linear")
    spread = np.std(observed)
    if spread < 0.25 or best.residual < 0.2 * spread:
        return best
    for kind in ("exponential", "cycle"):
        try:
            fraction = _exponential(observed, kind == "cycle")
        except ValueError:
            # A complete return can leave too little late motion to fit a rise.
            continue
        if kind == "cycle" and fraction[-1] > 0.8:
            continue
        candidate = _schedule(observed, fraction, kind)
        # Require at least 75% of the variance explained and a substantial
        # improvement over the simpler model to accept the extra parameters.
        if candidate.residual < min(0.5 * spread, 0.75 * best.residual):
            best = candidate
    return best


def infer_schedule(signal, kind="linear", fraction=None):
    """Use a supplied normalized schedule, a linear ramp or an inferred transient."""
    n = len(signal)
    observed_rows = np.flatnonzero(np.any(signal, axis=1))
    if len(observed_rows) < 8:
        raise ValueError("At least eight measured quadrature pairs are required")
    observed = np.interp(
        np.arange(n), observed_rows, envelope_shift(signal[observed_rows])
    )
    if fraction is not None:
        kind = "provided"
        fraction = np.asarray(fraction, dtype=float)
        if fraction.shape != (n,) or not np.isfinite(fraction).all():
            raise ValueError(f"Provide exactly {n} finite temperature fractions")
        if fraction.min() < 0 or fraction.max() > 1 or np.ptp(fraction) < 0.1:
            raise ValueError("Temperature fractions must vary within [0, 1]")
    elif kind == "auto":
        return _automatic(observed)
    elif kind == "stationary":
        fraction = np.zeros(n)
    elif kind == "linear":
        fraction = np.linspace(0, 1, n)
    elif kind in ("exponential", "cycle"):
        fraction = _exponential(observed, kind == "cycle")
    else:
        raise ValueError(f"Unknown schedule {kind!r}")
    return _schedule(observed, fraction, kind)
