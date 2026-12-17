"""Measure recovery of nonlinear trajectories and independent peak heights."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import voigt_profile

from nmr_tracks import Spectrum, estimate

from .benchmark import PROFILES, TOLERANCE, compare, match_tracks

ENVELOPES = ("decay", "growth", "flat", "recovery", "transient")


@dataclass
class Example:
    spectrum: Spectrum
    fraction: np.ndarray
    path: np.ndarray
    height: np.ndarray
    envelope: np.ndarray


def _heights(rng, t, count):
    """Shuffle decays, growth, flat lines, dips and transient gains in one scan."""
    labels = rng.permutation(np.arange(count) % len(ENVELOPES))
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


def simulate(profile, n, seed, *, crowded=False, missing=False, curved=True, delay=0.5):
    """Independent Voigt mixtures with different paths on heating and cooling."""
    rng = np.random.default_rng(seed)
    j = np.arange(n)
    t = j / (n - 1)
    g = t
    if profile != "linear":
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
    height, envelope = _heights(rng, t, count)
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


def match(path, predicted):
    """Associate whole traces once using a broad RMS gate for paired errors."""
    distance = np.empty((len(path), len(predicted)))
    for i, trace in enumerate(path):
        distance[i] = np.sqrt(
            np.mean(((predicted - trace) / TOLERANCE) ** 2, axis=(1, 2))
        )
    row, col = linear_sum_assignment(
        np.where(distance < 1.5, distance, 2 * len(path) + 1)
    )
    return {i: j for i, j in zip(row, col, strict=True) if distance[i, j] < 1.5}


def assess(example, estimates):
    """All detections count for F1. Compare errors on common identities."""
    truth = example.path
    results = {}
    common = set(range(len(truth)))
    for name, result in estimates.items():
        path = result.coordinates()
        matches = match(truth, path)
        common.intersection_update(matches)
        results[name] = (path, result.heights(), matches)

    indices = sorted(common)
    middle = np.ones(truth.shape[1], dtype=bool)
    middle[[0, -1, example.fraction.argmax()]] = False
    missing = ~np.any(example.spectrum.signal, axis=1)
    for name, (path, amp, matches) in results.items():
        # Count height success across all peaks, including missed detections
        # in the denominator. The paired medians below answer a different
        # question about errors for common, roughly localized identities.
        true, pred = match_tracks(truth, path)
        amplitude = example.height[true]
        relative_rms = np.sqrt(np.mean((amp[pred] - amplitude) ** 2, axis=1))
        height_hits = np.sum(relative_rms <= 0.1 * amplitude.mean(axis=1))
        row = dict(
            method=name,
            **compare(truth, path),
            interior_hits=compare(truth[:, middle], path[:, middle])["hits"],
            height_hits=int(height_hits),
            paired=len(indices),
        )
        if indices:
            selected = [matches[i] for i in indices]
            position = path[selected] - truth[indices]
            height = example.height[indices]
            error = (amp[selected] - height) / height.mean(axis=1, keepdims=True)
            rms = np.sqrt(np.mean(position[:, middle] ** 2, axis=1))
            amp_rms = np.sqrt(np.mean(error**2, axis=1))
            row.update(
                interior_rms_h=np.median(rms[:, 0]),
                interior_rms_n=np.median(rms[:, 1]),
                height_relative_rms=np.median(amp_rms),
            )
            for k, label in enumerate(ENVELOPES):
                subset = amp_rms[example.envelope[indices] == k]
                row[label + "_rms"] = np.median(subset) if len(subset) else None
            if missing.any():
                gap = np.sqrt(np.mean(position[:, missing] ** 2, axis=1))
                row.update(
                    gap_rms_h=np.median(gap[:, 0]),
                    gap_rms_n=np.median(gap[:, 1]),
                    gap_height_rms=np.median(
                        np.sqrt(np.mean(error[:, missing] ** 2, axis=1))
                    ),
                )
        yield row


def cases():
    """Keep the peak layout and receiver noise fixed across paired comparisons."""
    for i, (profile, n, crowded, _) in enumerate(
        product(PROFILES, (64, 128), (False, True), range(2))
    ):
        for curved, missing, delay in product([True, False], [False, True], [0, 0.5]):
            yield dict(
                profile=profile,
                n=n,
                seed=45780 + i,
                crowded=crowded,
                curved=curved,
                missing=missing,
                delay=delay,
            )


def run_case(params):
    case, weights, trajectory_weights = params
    example = simulate(**case)
    modes = {
        "endpoint": {},
        "flexible": dict(flexible=True),
        "temporal": dict(trajectory_weights=trajectory_weights, neural_only=True),
        "temporal_refined": dict(trajectory_weights=trajectory_weights),
    }
    estimates = {
        name: estimate(example.spectrum, case["profile"], weights=weights, **kwargs)
        for name, kwargs in modes.items()
    }
    return [dict(case, **row) for row in assess(example, estimates)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    parser.add_argument(
        "--trajectory-weights",
        type=Path,
        default=Path("learning/temporal/trajectory.npz"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("runs/curves.csv"))
    args = parser.parse_args()
    rows = []
    jobs = [(case, args.weights, args.trajectory_weights) for case in cases()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(run_case, jobs), 1):
            rows.extend(batch)
            print(f"Finished {i} of {len(jobs)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
