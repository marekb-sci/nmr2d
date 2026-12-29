"""Direct time-domain simulation and processing into complex indirect pairs."""

import numpy as np
from scipy.fft import fft, ifft

from .acquisition import COLUMNS


def window(points, first_point=0.5):
    """NMRPipe SP -off 0.5 -end 1 -pow 1, before zero filling."""
    w = np.cos(np.linspace(0, np.pi / 2, points))
    w[0] *= first_point
    return w


def direct_fid(p, rate, coupling):
    """Phased, on-resonance doublet with unit absorptive center after FT."""
    t2 = np.arange(p.direct_points) / p.h_sw
    decay = np.exp(-rate[..., None] * t2)
    decay *= np.cos(np.pi * coupling[..., None] * t2) * window(
        p.direct_points, p.first_point
    )
    return decay / decay.sum(axis=-1, keepdims=True)


def oscillation(pop):
    """The indirect phase restarts at each pair, at that pair's frequency."""
    p = pop.protocol
    angle = 2 * np.pi * p.t1 * p.n_mhz * (pop.path[..., 1] - p.n_carrier)
    return pop.height * np.exp(1j * (angle + pop.phase[:, None]))


def transform(pop):
    """Exact finite FID reference. Sum resonances before a single batched FT.

    The two quadrature channels each contain a *real* proton profile. Extend
    each proton FID by conjugate reflection before multiplying by the complex
    nitrogen oscillation. The reflected half then carries the same N phase.
    """
    p = pop.protocol
    fid = np.zeros((p.pairs, COLUMNS), dtype=complex)
    rotation = oscillation(pop)
    step = np.exp(-2j * np.pi * pop.x / COLUMNS)
    m = p.direct_points
    # Limit temporary storage to eight resonances at a time.
    for first in range(0, len(step), 8):
        i = slice(first, first + 8)
        line = direct_fid(p, pop.rate_h[i], pop.coupling[i, None])
        carrier = np.empty(line.shape, dtype=complex)
        carrier[..., 0] = 1 - 1j * pop.dispersion[i, None]
        carrier[..., 1:] = step[i, :, None]
        np.cumprod(carrier, axis=2, out=carrier)
        carrier *= 0.5 * line
        fid[:, :m] += np.einsum("ij,ijk->jk", rotation[i], carrier)
        # k=0 is shared by the two halves.
        reflected = np.einsum("ij,ijk->jk", rotation[i], carrier.conj())
        fid[:, 0] += reflected[:, 0]
        fid[:, -1:-m:-1] += reflected[:, 1:]
    return ifft(fid, axis=1, norm="forward")


def instrument(p, rng):
    """Residual direct quadrature imbalance and phase before calibration."""
    if p.fast_ramp:
        ratio = 0.74
        phase = 0.35 if p.protein == "GB3" else 0.06
    elif p.mode == "echo":
        ratio = 0.91
        phase = -0.18 if p.protein == "PDZ" else 0.04
    elif p.mode == "states":
        ratio = 0.94
        phase = -0.015 if p.protein == "PDZ" else 0.045
    else:
        ratio, phase = 0.97, 0.0
    return rng.normal(ratio, 0.014), rng.normal(phase, 0.035)


def distort(signal, ratio, phase):
    """Inverse of the inference calibration, acting on the two Fourier halves."""
    sign = np.sign(np.fft.fftfreq(signal.shape[1]))
    factor = ratio ** (0.5 * sign) * np.exp(-1j * phase * sign)
    return ifft(fft(signal, axis=1) * factor, axis=1)


def correct_baseline(signal, p):
    """Reproduce the optional constant correction on phased FT1 rows."""
    if p.baseline_points:
        return signal - signal[:, -p.baseline_points :].mean(1, keepdims=True)
    return signal


def _solvent_transient(p, offset, freq, highpass):
    """Broad, reproducible solvent-region signal in the first two pairs.

    The odd, filtered dispersion term dominates. A low-order cosine
    correction captures the broad curvature in the echo baselines.
    """
    tail = -np.divide(highpass, offset, out=np.zeros_like(offset), where=offset != 0)
    angle = 2 * np.pi * freq
    warming = p.start_c - 25
    if p.mode == "states":
        if p.protein == "GB3":
            shape = (11 - 0.21 * warming) * tail - 0.6 * np.cos(angle)
        else:
            shape = 6 * tail
    elif p.mode == "rance-kay":
        shape = (2.6 - 0.06 * warming) * tail
    elif p.baseline_points:
        # Use the periodic dispersive wing, pi*f*cot(pi*f) times 1/offset.
        taper = np.sinc(2 * freq) / np.sinc(freq) ** 2
        ripple = 0.21 * np.cos(angle) - 0.25 * np.cos(2 * angle)
        shape = (12 if p.protein == "GB3" else 4.5) * (tail * taper + ripple)
    elif p.protein == "PDZ":
        shape = tail
    else:
        shape = (14 if p.slow else 9) * tail + 0.75 - 0.55 * np.cos(angle)
    second = 0.47 if p.mode == "echo" else 0.3
    return np.stack((shape, second * shape))


def background(p, rng, *, transient=True):
    """Windowed receiver noise plus broad, row-dependent baseline structure."""

    def white(cols):
        shape = (p.pairs, cols)
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    # The covariance of a real, windowed FT is the cosine transform of w².
    # Mirror the variance to sample both independent quadratures together.
    w = window(p.direct_points, p.first_point)
    scale = np.zeros(COLUMNS)
    scale[: len(w)] = w
    scale[-1 : -len(w) : -1] = w[1:]
    scale[0] *= np.sqrt(2)
    noise = ifft(white(COLUMNS) * scale, axis=1, norm="forward")
    noise /= np.linalg.norm(scale)

    h = p.h_left - p.h_step * np.arange(COLUMNS)
    offset = h - 4.773
    # Subtracting a +/-16 point boxcar in time has this response in
    # frequency. Retain a small floor for imperfect solvent suppression.
    freq = offset * p.h_mhz / p.h_sw
    lowpass = np.sinc(33 * freq) / np.sinc(freq)
    highpass = 1 - lowpass
    noise *= np.hypot(highpass, 0.35 * lowpass)
    early = _solvent_transient(p, offset, freq, highpass) if transient else 0
    # A short correlation between successive baseline offsets is visible
    # in the blank bands. The receiver component stays independent over t1.
    rho = -0.09 if p.protein == "GB1" else 0.3
    shared = white(1)
    baseline = (shared + rho * np.roll(shared, 1, axis=0)) / np.sqrt(1 + rho**2)
    baseline[0] = shared[0]
    if p.protein == "GB1":
        baseline.imag *= 1.18
        signal = 0.89 * noise + 0.40 * baseline
        signal[:2] += early
        return signal

    # Off-band covariance stays nonzero at long lags, and the solvent
    # residual changes sign between the two sides of the carrier.
    level = 0.22 if p.protein == "GB3" else 0.10
    if p.mode == "echo":
        level *= 0.68
    tail = 6.7 * highpass * offset / (offset**2 + 0.12**2)
    signal = np.sqrt(1 - level**2) * noise + level * baseline * tail
    if p.protein == "GB3" and p.mode == "states":
        # Weak, predominantly alternating signals in the aliphatic band.
        # They fall outside the detector crop but affect noise scaling.
        band = (h > 0) & (h < 2.8)
        centers = rng.uniform(0.35, 2.45, (21, 1))
        lines = 1 / (1 + ((h[band] - centers) / 0.019) ** 2)
        angle = rng.normal(np.pi, 0.48, (1, len(centers)))
        time = np.arange(p.pairs)[:, None]
        level = 3.4 * np.exp(-0.02 * (p.hot_c - 25))
        signal[:, band] += level * (np.exp(time * (1j * angle - 0.008)) @ lines)
    if p.fast_ramp:
        center = 4.23 if p.protein == "GB3" else 5.12
        water = np.exp(-0.5 * ((h - center) / 0.21) ** 2)
        signal += 21 * water * white(1)
    signal[:2] += early
    return correct_baseline(signal, p)


def noise_scale(signal, p):
    """Use the same blank-band estimator as the FT1 reader."""
    h = p.h_left - p.h_step * np.arange(COLUMNS)
    measured = signal[np.any(signal != 0, axis=1)]
    blank = measured[:, (h < 2) | (h > 11.5)]
    return np.median(np.abs(blank)) / np.sqrt(2 * np.log(2))
