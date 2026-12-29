"""Approximate coarse fits for online, neighbor-subtracted temporal examples."""

from dataclasses import fields

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from . import kernels
from .sequence import N_SCALE, RADIUS, X_SCALE, features
from .sequence_data import ENVELOPES, Series
from .stream import scenes


def chord(path, g, weights):
    """Project onto a straight coarse trajectory, using its phase sensitivity."""
    w = weights / weights.sum(1, keepdims=True)
    center = (w * path).sum(1, keepdims=True)
    u = g - (w * g).sum(1, keepdims=True)
    slope = (w * u * (path - center)).sum(1) / (w * u**2).sum(1).clip(1e-10)
    return center + slope[:, None] * u


def coarse(sample, rng):
    """Approximate first-pass errors measured with a frozen detector and fitter.

    The proxy can be generated without any checkpoint on the training VM.
    Nitrogen frequency is especially uncertain at the beginning of a fast rise.
    """
    pop = sample.pop
    p = pop.protocol
    policy = p.calibration.coarse
    g = sample.estimated
    weight = pop.height**2 * sample.observed
    weight[:, 0] *= policy.first_weight
    x = chord(pop.x, g, weight)
    n = chord(pop.path[..., 1], g, weight * p.t1**2)
    mean = pop.height.mean(1, keepdims=True)
    weak = 1 / mean.clip(policy.weak_floor)

    def error():
        return rng.standard_t(policy.error_df, size=mean.shape).clip(
            -policy.error_limit, policy.error_limit
        )

    # Fitting an unresolved doublet by a single pseudo-Voigt biases both
    # the center (when dispersive) and the fitted peak height.
    split = pop.coupling[:, None] / (2 * p.h_step * p.h_mhz)
    base, slope = policy.dispersion_bias
    x += pop.dispersion[:, None] * (base + slope * split**2)
    base, slope = policy.x_error_pixels
    x += (base + slope * weak) * ((1 - g) * error() + g * error())
    start_sd = (
        policy.n_start_exponential_ppm
        if p.profile == "exponential"
        else policy.n_start_ppm
    )
    n += (start_sd + policy.n_start_weak_ppm * weak) * (1 - g) * error()
    base, slope = policy.n_end_error_ppm
    n += (base + slope * weak) * g * error()
    bias = (
        policy.gb1_bias if p.protein == "GB1" else policy.other_bias
    ) + policy.split_bias * split**2
    base, slope = policy.scale_error
    scale = mean * np.exp(bias + (base + slope * weak) * error())
    return x, n, scale.clip(policy.scale_floor)


def _subtract(sample, rng, x, n, scale):
    """Subtract imperfect pseudo-Voigt fits on the common acquisition grid."""
    pop, tensor = sample.pop, sample.tensor
    p = pop.protocol
    policy = p.calibration.coarse
    hz = p.h_step * p.h_mhz
    gamma = pop.rate_h / (2 * np.pi * hz)
    splitting = pop.coupling[:, None] / (2 * hz)
    # Approximate central widths and shoulders of the processed multiplets.
    width = np.sqrt(
        gamma**2 + policy.width_pixels**2 + policy.width_split * splitting**2
    )
    width *= 1 if p.protein == "GB1" else policy.bruker_width_factor
    base, slope = policy.gaussian_mix
    mix = ((base + slope * splitting**2) / gamma).clip(policy.mix_floor, 1)
    z = (sample.columns - tensor(x)[..., None]) / tensor(width)[..., None]
    dispersion = tensor(policy.dispersion_factor * pop.dispersion)[:, None, None]
    fraction = tensor(mix)[..., None]
    profile = (1 - fraction + dispersion * z) / (1 + z.square())
    profile += fraction * torch.exp(-np.log(2) * z.square())

    # A smooth coarse fit misses point jitter and some weak neighbors.
    smoothed = gaussian_filter1d(pop.height, p.pairs * policy.smooth_fraction, axis=1)
    height = smoothed * scale / smoothed.mean(1, keepdims=True)
    keep = rng.random(scale.shape) > policy.miss_scale / scale.clip(policy.scale_floor)
    angle = 2 * np.pi * p.n_mhz * p.t1
    error = angle * (pop.path[..., 1] - n)
    # The optimizer also fits a constant phase, absorbing the mean error.
    w = height**2 * sample.observed
    offset = (error * w).sum(1) / w.sum(1)
    phase = angle * (n - p.n_carrier)
    phase += (pop.phase + offset + rng.normal(0, policy.phase_sd_rad, len(pop.path)))[
        :, None
    ]
    fit = torch.polar(tensor(height * keep), tensor(phase))[..., None] * profile
    residual = kernels.combine(sample.columns, sample.values - fit, sample.wings)
    return residual + sample.noise, fit


def select_peaks(pop, count, rng):
    """Approximate the reduced chance of detecting a weak peak."""
    prob = np.minimum(
        1, pop.height.mean(1) / pop.protocol.calibration.coarse.selection_height
    )
    return rng.choice(len(prob), count, replace=False, p=prob / prob.sum())


def temporal_windows(sample, indices, rng, amplitude):
    """Add the selected fit back, interpolate, and demodulate at its frequency."""
    pop, tensor = sample.pop, sample.tensor
    p = pop.protocol
    count = len(indices)
    x, n, scale = coarse(sample, rng)
    residual, fitted = _subtract(sample, rng, x, n, scale)
    i = tensor(indices, torch.long)
    position = tensor(x[indices])
    center = position.floor().long()
    dx = position - center
    columns = center[..., None] + torch.arange(
        -RADIUS, RADIUS + 2, device=sample.device
    )
    local = columns - sample.columns[i, :, :1]
    own = fitted[i].gather(2, local.clamp(0, fitted.shape[-1] - 1))
    own *= (local >= 0) & (local < fitted.shape[-1])
    rows = torch.arange(p.pairs, device=sample.device)[:, None]
    raw = residual[rows, columns] + own
    patch = raw[..., :-1] + dx[..., None] * (raw[..., 1:] - raw[..., :-1])
    phase = tensor(2 * np.pi * p.t1 * p.n_mhz).expand(count, -1)
    angle = -phase * tensor(n[indices] - p.n_carrier)
    lines = patch * torch.polar(torch.ones_like(angle), angle)[..., None]
    estimated, observed, profile, fraction, h_step = sample.metadata(count)
    inputs = features(lines, estimated, phase, tensor(scale[indices, 0]), observed)
    height = pop.height[indices]
    targets = np.stack(
        (
            (pop.x[indices] - x[indices]) / X_SCALE,
            (pop.path[indices, :, 1] - n[indices]) / N_SCALE,
            np.log(height / scale[indices]),
        ),
        1,
    )
    path = np.stack((pop.x[indices], pop.path[indices, :, 1]), -1)
    path -= path[:, :1].copy()
    # Report the observed trend rather than assigning a random shape family.
    if amplitude == "constant":
        labels = np.full(count, ENVELOPES.index("flat"))
    else:
        quarter = p.pairs // 4
        ratio = np.median(height[:, -quarter:], axis=1) / np.median(
            height[:, :quarter], axis=1
        )
        labels = np.where(
            ratio > 1, ENVELOPES.index("growth"), ENVELOPES.index("decay")
        )
    return Series(
        inputs,
        tensor(targets),
        observed,
        profile,
        tensor(labels, torch.long),
        fraction,
        tensor(path),
        h_step,
    )


def temporal_batch(stream, size, n):
    batches = []
    for sample, count in scenes(
        stream, size, n, stream.calibration.training.candidates_per_scan
    ):
        indices = select_peaks(sample.pop, count, stream.rng)
        batches.append(temporal_windows(sample, indices, stream.rng, stream.amplitude))
    return Series(
        *(torch.cat([getattr(b, f.name) for b in batches]) for f in fields(Series))
    )
