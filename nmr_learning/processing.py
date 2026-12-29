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
    r = p.calibration.receiver
    if p.fast_ramp:
        ratio, phase = r.gb3_fast if p.protein == "GB3" else r.pdz_fast
    elif p.mode == "echo":
        ratio, phase = r.gb3_echo if p.protein == "GB3" else r.pdz_echo
    elif p.mode == "states":
        ratio, phase = r.gb3_states if p.protein == "GB3" else r.pdz_states
    else:
        ratio, phase = r.rance_kay
    return rng.normal(ratio, r.ratio_sd), rng.normal(phase, r.phase_sd)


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
    t = p.calibration.transient
    if p.mode == "states":
        if p.protein == "GB3":
            level = t.gb3_states[0] + t.gb3_states[1] * warming
            shape = level * tail + t.gb3_states_cosine * np.cos(angle)
        else:
            shape = t.pdz_states * tail
    elif p.mode == "rance-kay":
        shape = (t.rance_kay[0] + t.rance_kay[1] * warming) * tail
    elif p.full_echo:
        # Use the periodic dispersive wing, pi*f*cot(pi*f) times 1/offset.
        taper = np.sinc(2 * freq) / np.sinc(freq) ** 2
        ripple = t.ripple[0] * np.cos(angle) + t.ripple[1] * np.cos(2 * angle)
        shape = (t.gb3_full if p.protein == "GB3" else t.pdz_full) * (
            tail * taper + ripple
        )
    elif p.protein == "PDZ":
        shape = t.pdz_echo * tail
    else:
        shape = (
            (t.gb3_slow if p.slow else t.gb3_fast) * tail
            + t.gb3_offset
            + t.gb3_cosine * np.cos(angle)
        )
    second = t.echo_second if p.mode == "echo" else t.other_second
    return np.stack((shape, second * shape))


def background(p, rng, *, transient=True):
    """Windowed receiver noise plus broad, row-dependent baseline structure."""

    b = p.calibration.background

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
    offset = h - p.h_carrier
    # Subtracting a boxcar in time has this response in
    # frequency. Retain a small floor for imperfect solvent suppression.
    freq = offset * p.h_mhz / p.h_sw
    lowpass = np.sinc((2 * b.solvent_half_points + 1) * freq) / np.sinc(freq)
    highpass = 1 - lowpass
    noise *= np.hypot(highpass, b.solvent_floor * lowpass)
    early = _solvent_transient(p, offset, freq, highpass) if transient else 0
    # A short correlation between successive baseline offsets is visible
    # in the blank bands. The receiver component stays independent over t1.
    rho = b.varian_rho if p.protein == "GB1" else b.bruker_rho
    shared = white(1)
    baseline = (shared + rho * np.roll(shared, 1, axis=0)) / np.sqrt(1 + rho**2)
    baseline[0] = shared[0]
    if p.protein == "GB1":
        baseline.imag *= b.varian_imaginary
        signal = b.varian_noise * noise + b.varian_baseline * baseline
        signal[:2] += early
        return signal

    # Off-band covariance stays nonzero at long lags, and the solvent
    # residual changes sign between the two sides of the carrier.
    level = b.gb3_level if p.protein == "GB3" else b.pdz_level
    if p.mode == "echo":
        level *= b.echo_factor
    tail = b.tail_scale * highpass * offset / (offset**2 + b.tail_width_ppm**2)
    signal = np.sqrt(1 - level**2) * noise + level * baseline * tail
    if p.protein == "GB3" and p.mode == "states":
        # Weak, predominantly alternating signals in the aliphatic band.
        # They fall outside the detector crop but affect noise scaling.
        low, high = b.aliphatic_band_ppm
        band = (h > low) & (h < high)
        centers = rng.uniform(*b.aliphatic_centers_ppm, (b.aliphatic_count, 1))
        lines = 1 / (1 + ((h[band] - centers) / b.aliphatic_width_ppm) ** 2)
        angle = rng.normal(np.pi, b.aliphatic_phase_sd, (1, len(centers)))
        time = np.arange(p.pairs)[:, None]
        level = b.aliphatic_level * np.exp(-b.aliphatic_loss_per_k * (p.hot_c - 25))
        signal[:, band] += level * (
            np.exp(time * (1j * angle - b.aliphatic_decay_per_pair)) @ lines
        )
    if p.fast_ramp:
        center = b.gb3_water_ppm if p.protein == "GB3" else b.pdz_water_ppm
        water = np.exp(-0.5 * ((h - center) / b.water_width_ppm) ** 2)
        signal += b.water_level * water * white(1)
    signal[:2] += early
    return correct_baseline(signal, p)


def noise_scale(signal, p):
    """Use the same blank-band estimator as the FT1 reader."""
    h = p.h_left - p.h_step * np.arange(COLUMNS)
    measured = signal[np.any(signal != 0, axis=1)]
    blank = measured[:, (h < 2) | (h > 11.5)]
    return np.median(np.abs(blank)) / np.sqrt(2 * np.log(2))
