"""Measure recovery of nonlinear trajectories and independent peak heights."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import voigt_profile

from nmr_tracks import Spectrum

from .endpoints import PROFILES

ENVELOPES = ("decay", "growth", "flat", "recovery", "transient")


@dataclass
class Example:
    spectrum: Spectrum
    fraction: np.ndarray
    path: np.ndarray
    height: np.ndarray
    envelope: np.ndarray


def _heights(rng, t, count, amplitude):
    """Shuffle decays, growth, flat lines, dips and transient gains in one scan."""
    order = rng.permutation(count)
    if amplitude == "constant":
        labels = np.full(count, ENVELOPES.index("flat"))
    elif amplitude == "variable":
        varying = [i for i, name in enumerate(ENVELOPES) if name != "flat"]
        labels = np.take(varying, order % len(varying))
    elif amplitude == "mixed":
        labels = order % len(ENVELOPES)
    else:
        raise ValueError(f"Unknown amplitude model {amplitude}")
    scale = rng.uniform(0.9, 2.2, (count, 1))
    center = rng.uniform(0.3, 0.7, (count, 1))
    width = rng.uniform(0.09, 0.18, (count, 1))
    bump = np.exp(-0.5 * ((t - center) / width) ** 2)
    envelope = np.choose(
        labels[:, None],
        [
            np.exp(-scale * t),
            0.35 + t * scale,
            np.ones_like(t),
            1 - 0.75 * bump,
            0.45 + bump,
        ],
    )
    strength = np.exp(rng.normal(np.log(22), 0.58, (count, 1))).clip(6, 80)
    return strength * envelope / envelope.mean(axis=1, keepdims=True), labels


def simulate(
    profile,
    n,
    seed,
    *,
    crowded=False,
    missing=False,
    curved=True,
    delay=0.5,
    amplitude="mixed",
):
    """Independent Voigt mixtures with different paths on heating and cooling."""
    rng = np.random.default_rng(seed)
    j = np.arange(n)
    t = j / (n - 1)
    g = t
    if profile == "control":
        g = np.zeros_like(t)
        curved = False
    elif profile != "linear":
        g = 1 - np.exp(-((np.maximum(t - 0.025, 0) / 0.18) ** 1.5))
        if profile == "cycle":
            g *= np.exp(-((np.maximum(t - 0.56, 0) / 0.17) ** 1.4))
        g /= g.max()

    count = 50 if crowded else 15
    columns = 400
    x0 = (
        rng.uniform(35, columns - 19, count)
        if crowded
        else np.linspace(37, columns - 19, count)
    )
    n0 = rng.uniform(105, 129, count)
    dx = rng.normal(-9, 3.7, count).clip(-22, 5)
    dn = rng.normal(0, 0.16, count).clip(-0.5, 0.5)
    if crowded:
        # A pair crosses in H, another pair moves together for the entire scan.
        x0[1], n0[1] = x0[0] + 8, n0[0] + 1.5
        dx[:2] = [-3, -17]
        x0[3], n0[3] = x0[2] + 1.5, n0[2] + 0.7
        dx[3] = dx[2]

    def deviations(scale):
        waves = np.array(
            [
                np.sin(np.pi * g),
                np.sin(2 * np.pi * g),
                np.sin(2 * np.pi * t),
                np.sin(3 * np.pi * t),
            ]
        )
        coeff = rng.normal(size=(count, 4)).clip(-2, 2)
        return (coeff * [0.85, 0.42, 0.5, 0.2]) @ waves * scale * curved

    # A time-dependent component permits hysteresis at the same temperature.
    x = x0[:, None] + dx[:, None] * g + deviations(1.5)
    nitrogen = n0[:, None] + dn[:, None] * g + deviations(0.065)
    height, envelope = _heights(rng, t, count, amplitude)
    shape = n, columns
    signal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    for k in range(count):
        gamma = rng.uniform(0.65, 1.4) * (1 + rng.uniform(-0.18, 0.18) * g)
        sigma = rng.uniform(0.8, 1.35)
        distance = np.arange(columns) - x[k, :, None]
        line = voigt_profile(distance, sigma, gamma[:, None])
        line /= voigt_profile(0, sigma, gamma[:, None])
        phase = 2 * np.pi * (j + delay) * (nitrogen[k] - 117) / 35 + rng.normal(
            0, 0.024
        )
        signal += (height[k] * np.exp(1j * phase))[:, None] * line
    if missing:
        # A contiguous block plus scattered omitted quadrature pairs.
        signal[n // 3 : n // 3 + n // 16] = 0
        signal[rng.choice(n, n // 10, replace=False)] = 0
    scan = Spectrum(signal, 10.1, 0.00782, 117, 35 / n, 2100, delay)
    path = np.stack((scan.proton(x), nitrogen), axis=-1)
    return Example(scan, g, path, height, envelope)


def cases():
    """Keep the peak layout and receiver noise fixed across paired comparisons."""
    for i, (profile, n, crowded, _) in enumerate(
        product(PROFILES, (64, 128), (False, True), range(2))
    ):
        for curved, missing, delay in product([True, False], [False, True], [0, 0.5]):
            yield dict(
                profile=profile,
                n=n,
                seed=55780 + i,
                crowded=crowded,
                curved=curved,
                missing=missing,
                delay=delay,
            )
