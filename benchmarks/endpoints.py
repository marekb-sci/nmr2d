"""Blind full-scan benchmark with a simulator independent of the patch generator."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import voigt_profile

from nmr_learning.matching import POSITION_TOLERANCE as TOLERANCE
from nmr_learning.matching import match_starts
from nmr_tracks import Spectrum, estimate

PROFILES = ("linear", "exponential", "cycle")
REGIMES = ("isolated", "crowded", "weak")


def simulate(
    profile,
    n,
    regime,
    seed,
    delay=0.5,
    gaps="periodic",
    *,
    rise_pairs=11,
    motion_scale=1.0,
):
    """Simulate Voigt lines, realistic evolution, crossings and common phase errors."""
    rng = np.random.default_rng(seed)
    j = np.arange(n)
    t = j / (n - 1)
    g = t
    if profile != "linear":
        # The thermal transient spans a similar number of increments for
        # the two scan lengths. The 128-pair case has less early N leverage.
        g = 1 - np.exp(-((np.maximum(j - 1, 0) / rise_pairs) ** 1.55))
        if profile == "cycle":
            g *= np.exp(-((np.maximum(j - 0.54 * n, 0) / 12) ** 1.3))
        g /= g.max()

    count = {"isolated": 24, "crowded": 76, "weak": 56}[regime]
    width = 384
    x0 = rng.uniform(38, width - 18, count)
    n0 = rng.uniform(106, 128, count)
    dx = rng.normal(-9, 3.8, count).clip(-24, 6)
    dn = rng.normal(0, 0.17, count).clip(-0.65, 0.65)
    if regime == "isolated":
        # Stagger both coordinates on a grid.
        x0 = np.linspace(37, width - 20, count)
        n0 = 107 + 4 * (np.arange(count) % 6) + rng.normal(0, 0.2, count)
    else:
        # Force two H crossings with different indirect separations.
        x0[1:4:2] = x0[:4:2] + 8
        dx[:4] = [-3, -18, -1, -14]
        n0[1:4:2] = n0[:4:2] + [0.42, 2.0]
    dx *= motion_scale
    dn *= motion_scale
    scale = {"isolated": 35, "crowded": 23, "weak": 4.5}[regime]
    amp = scale * np.exp(rng.normal(0, 0.55, count)).clip(0.35, 3.0)
    x = x0[:, None] + dx[:, None] * g
    nitrogen = n0[:, None] + dn[:, None] * g
    shape = n, width
    signal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    for k in range(count):
        gamma = rng.uniform(0.70, 1.4) * (1 + rng.uniform(-0.2, 0.2) * g)
        sigma = rng.uniform(0.75, 1.35)
        distance = np.arange(width) - x[k, :, None]
        line = voigt_profile(distance, sigma, gamma[:, None])
        line /= voigt_profile(0, sigma, gamma[:, None])
        decay = np.exp(-rng.uniform(0.6, 2.6) * t + rng.normal(0, 0.14) * g)
        phase = 2 * np.pi * (j + delay) * (nitrogen[k] - 117) / 35
        rotation = np.exp(1j * (phase + rng.normal(0, 0.025)))
        signal += (amp[k] * decay / decay.mean() * rotation)[:, None] * line
    side = np.sign(np.fft.fftfreq(width))
    response = np.exp(side * (0.03 - 0.05j))
    signal = np.fft.ifft(np.fft.fft(signal, axis=1) * response, axis=1)
    if regime == "weak" and gaps != "none":
        omitted = np.arange(5, n, 11)
        if gaps == "random":
            omitted = rng.choice(n, len(omitted), replace=False)
        signal[omitted] = 0
    spectrum = Spectrum(signal, 10.1, 0.00782, 117, 35 / n, 2100, delay)
    truth = np.stack((spectrum.proton(x), nitrogen), axis=-1)
    return spectrum, truth, g


def match_tracks(truth, predicted):
    """Freeze IDs from the first positions, including tracks that later fail."""
    row, col, _ = match_starts(truth[:, 0], predicted[:, 0])
    return row, col


def position_hits(expected, fitted):
    """Test both coordinates at each increment of already paired tracks."""
    return np.all(abs(fitted - expected) <= TOLERANCE, axis=-1)


def compare(truth, predicted):
    """Credit a track once only if both axes pass at every increment."""
    row, col = match_tracks(truth, predicted)
    correct = position_hits(truth[row], predicted[col]).all(axis=1)
    errors = predicted[col[correct]] - truth[row[correct]]
    hits = len(errors)
    rms = np.sqrt(np.mean(errors**2, axis=(0, 1))) if hits else [None, None]
    return dict(
        true=len(truth),
        predicted=len(predicted),
        matching="start_only",
        assigned=len(row),
        hits=hits,
        precision=hits / max(1, len(predicted)),
        recall=hits / max(1, len(truth)),
        f1=2 * hits / max(1, len(truth) + len(predicted)),
        hit_rms_h_ppm=rms[0],
        hit_rms_n_ppm=rms[1],
    )


def cases(study_gaps):
    settings = product(PROFILES, REGIMES, (64, 128), (0.0, 0.5))
    for index, (profile, regime, n, delay) in enumerate(settings):
        # Compare both dwell conventions on identical underlying trajectories.
        seed = 76103 + index // 2
        if study_gaps and regime != "weak":
            continue
        patterns = ("none", "random", "periodic") if study_gaps else ("periodic",)
        for gaps in patterns:
            yield profile, regime, n, delay, seed, gaps


def run(weights, out, study_gaps=False):
    options = [{}]
    if weights:
        options.extend([dict(weights=weights, neural_only=True), dict(weights=weights)])
    rows = []
    for profile, regime, n, delay, seed, gaps in cases(study_gaps):
        spectrum, truth, fraction = simulate(profile, n, regime, seed, delay, gaps)
        for kwargs in options:
            # Infer the schedule and calibrate using only the supplied complex
            # spectrum. Even the noiseless profile is withheld from the fit.
            result = estimate(spectrum, profile, **kwargs)
            stats = compare(truth, result.coordinates())
            schedule_rms = np.sqrt(np.mean((result.schedule.fraction - fraction) ** 2))
            row = dict(
                method=result.method,
                profile=profile,
                regime=regime,
                n=n,
                delay=delay,
                seed=seed,
                fraction_rms=schedule_rms,
                **stats,
            )
            if study_gaps:
                row["gaps"] = gaps
            rows.append(row)
            print(
                profile,
                regime,
                n,
                delay,
                result.method,
                f"F1 {stats['f1']:.3f}",
                flush=True,
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, help="include both neural modes in the benchmark"
    )
    parser.add_argument(
        "--study-gaps",
        action="store_true",
        help="compare complete, randomly masked and periodically masked weak spectra",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "gaps.csv" if args.study_gaps else "benchmark.csv"
    run(args.weights, args.out or Path("runs") / name, args.study_gaps)


if __name__ == "__main__":
    main()
