"""Coherent search for moving peaks in the mixed time/frequency plane."""

from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage

from .fit import line_shape


@dataclass(frozen=True)
class Seed:
    x0: float
    x1: float
    f0: float
    f1: float
    height: float
    neural_score: float | None = None


def _shift_rows(data, shifts):
    """Sample each trace at a different fractional shift in proton pixels."""
    base = np.floor(shifts).astype(int)
    weight = (shifts - base)[:, None]
    row = np.arange(len(data))[:, None]
    index = np.arange(data.shape[1]) + base[:, None]
    valid = (index >= 0) & (index < data.shape[1] - 1)
    index = index.clip(0, data.shape[1] - 2)
    return ((1 - weight) * data[row, index] + weight * data[row, index + 1]) * valid


def search(spectrum, schedule, residual=None, *, fixed_n=False):
    """Maximize a phase-sensitive Fourier sum over trial H and N displacements."""
    z = spectrum.signal if residual is None else residual
    n, width = z.shape
    g = schedule.fraction
    phase = spectrum.phase
    # Position the trial grid near the best-observed part of the track.
    window = np.exp(-np.arange(n) / n)
    window[0] *= 0.3
    window[~np.any(spectrum.signal, axis=1)] = 0
    x_ref = np.average(g, weights=window)
    f_ref = np.average(g, weights=window * phase**2)
    line = line_shape(np.arange(-6, 7) / 1.85).values
    traces = ndimage.convolve1d(z, line / (line @ line), axis=1, mode="constant")
    traces = (traces * (window / window.sum())[:, None]).astype(np.complex64)
    size = 4 * n
    bins = fft.fftfreq(size) * n
    phase_zero = np.exp(-2j * np.pi * bins * spectrum.delay / n).astype(np.complex64)
    best = np.full((size, width), -np.inf, dtype=np.float32)
    dx = np.zeros_like(best)
    df = np.zeros_like(best)

    typical = schedule.shift
    span = max(abs(typical) + 5, 9)
    h_trials = typical + np.arange(-span, span + 1.5, 3.0)
    # A short transient near j=0 has little indirect phase leverage.
    leverage = np.max(np.abs(phase * (g - f_ref)))
    step = 1.5 / max(leverage, 1e-6)
    count = int(round(0.8 / spectrum.n_step / step))
    if count:
        step = min(0.65 / spectrum.n_step, step)
    n_trials = np.arange(-count, count + 1) * step
    if fixed_n:
        n_trials = [0.0]
    if schedule.kind == "stationary":
        h_trials = n_trials = [0.0]
    for dh in h_trials:
        shifted = _shift_rows(traces, dh * (g - x_ref)).astype(np.complex64)
        for dn in n_trials:
            rotation = np.exp(-1j * phase * (g - f_ref) * dn).astype(np.complex64)
            # In this orientation positive frequencies are positive 15N offsets.
            ft = fft.fft(shifted * rotation[:, None], n=size, axis=0)
            score = (ft * phase_zero[:, None]).real
            better = score > best
            dx[better] = dh
            df[better] = dn
            np.maximum(best, score, out=best)
    maxima = best == ndimage.maximum_filter(best, size=(5, 5), mode=("wrap", "nearest"))
    row, col = np.where(maxima & (best > 0.5))
    order = np.argsort(-best[row, col])
    seeds = []
    for r, x in zip(row[order], col[order]):
        x0 = x - x_ref * dx[r, x]
        f0 = bins[r] - f_ref * df[r, x]
        seeds.append(Seed(x0, x0 + dx[r, x], f0, f0 + df[r, x], float(best[r, x])))
    return seeds
