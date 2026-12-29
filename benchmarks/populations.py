"""Reproduce the temperature, curvature and apparent height calibration checks."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from benchmarks.fidelity import catalog
from nmr_learning.acquisition import PROTEINS, draw, protocol
from nmr_tracks.artifacts import output_directory, read_scan, write_csv
from nmr_tracks.experiments import TEMPERATURES, stable_path
from nmr_tracks.pairing import read_list


def methanol(folder):
    """Fit the separation in the first 50-trace Varian series after dummy scans."""
    t = np.loadtxt(folder / "time_Warszawa.txt")
    spectra = np.loadtxt(
        folder / "45_50_Warszawa.csv", skiprows=1, usecols=range(len(t) + 1)
    )

    def maxima(low, high):
        data = spectra[(spectra[:, 0] > low) & (spectra[:, 0] < high)]
        j = np.arange(1, len(t) + 1)
        i = data[:, 1:].argmax(0)
        a, b, c = data[i - 1, j], data[i, j], data[i + 1, j]
        offset = 0.5 * (c - a) / (2 * b - a - c)
        return data[i, 0] + offset * np.median(np.diff(data[:, 0]))

    def model(t, offset, scale, rate):
        return offset + scale * np.exp(-rate * t)

    delta = maxima(4.2, 5) - maxima(3, 3.8)
    for start in (0, 8):
        x, y = t[start:], delta[start:]
        opt, _ = curve_fit(model, x, y, p0=[1.28, 0.06, 0.012])
        rms = np.sqrt(np.mean((model(x, *opt) - y) ** 2))
        yield dict(
            start_s=x[0],
            end_s=x[-1],
            samples=len(x),
            rate_per_s=opt[2],
            asymptote_ppm=opt[0],
            scale_ppm=opt[1],
            residual_rms_ppm=rms,
        )


def geometry(points, temperatures):
    """Summarize displacement per kelvin and distance from the endpoint chord."""
    span = temperatures[-1] - temperatures[0]
    slopes = (points[:, -1] - points[:, 0]) * 1000 / span
    predicted = (
        points[:, :1]
        + slopes[:, None] * (temperatures[1:-1, None] - temperatures[0]) / 1000
    )
    residual = 1000 * (points[:, 1:-1] - predicted)
    stats = dict(count=len(points), hn_corr=np.corrcoef(slopes.T)[0, 1])
    for i, axis in enumerate(("h", "n")):
        stats[axis + "_slope_ppb_k"] = np.median(slopes[:, i])
        stats[axis + "_sd_ppb_k"] = np.std(slopes[:, i])
        stats[axis + "_bend_ppb"], stats[axis + "_bend_p90_ppb"] = np.quantile(
            abs(residual[..., i]), [0.5, 0.9]
        )
    return stats


def positions(exp, repeats):
    protein = exp.protein
    hot = 40 if protein == "GB1" else 37.7
    temps = np.array([25, 30, 35, hot])
    lists = {t: read_list(stable_path(exp, t)) for t in TEMPERATURES[protein]}
    labels = sorted(set.intersection(*(set(table) for table in lists.values())))
    actual = np.array([[lists[t][name] for t in temps] for name in labels])
    yield dict(protein=protein, source="stable", **geometry(actual, temps))
    # Evaluate at the same temperatures by interpolating between adjacent pairs.
    p = protocol(protein, "linear", hot_c=hot)
    rng = np.random.default_rng(37521)
    t = (temps - 25) / (hot - 25) * (p.pairs - 1)
    left = t.astype(int).clip(0, p.pairs - 2)
    paths = []
    for _ in range(repeats):
        pop = draw(p, rng)
        x = pop.path[pop.named]
        paths.append(x[:, left] + (x[:, left + 1] - x[:, left]) * (t - left)[:, None])
    yield dict(
        protein=protein, source="calibrated", **geometry(np.vstack(paths), temps)
    )


def height_stats(rows):
    """Pool tracks of different lengths, giving each track equal weight."""
    means, ratios = [], []
    for heights in rows:
        q = heights.shape[1] // 4
        means.extend(heights.mean(1))
        ratios.extend(
            np.median(heights[:, -q:], axis=1) / np.median(heights[:, :q], axis=1)
        )
    low, middle, high = np.quantile(ratios, [0.1, 0.5, 0.9])
    return dict(
        count=len(means),
        mean_height_median=np.median(means),
        ratio_p10=low,
        ratio_median=middle,
        ratio_p90=high,
        growth_fraction=np.mean(np.array(ratios) > 1),
    )


def heights(scans, repeats, paired):
    rng = np.random.default_rng(64582)
    for protein in PROTEINS:
        measured, calibrated = [], []
        for exp, p in scans:
            if exp.protein != protein or exp.control:
                continue
            fit = read_scan(paired / exp.name, "paired")
            measured.append(
                np.array([r["height"] for r in fit.tracks if r["assignment"]])
            )
            for _ in range(repeats):
                pop = draw(p, rng)
                calibrated.append(pop.height[pop.named])
        yield dict(protein=protein, source="fitted", **height_stats(measured))
        yield dict(protein=protein, source="calibrated", **height_stats(calibrated))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=64)
    cli.add_argument(
        "--paired", type=Path, help="also compare fitted peak height proxies"
    )
    args = cli.parse_args(argv)
    if args.repeats < 1:
        cli.error("Use a positive repeat count")
    output_directory(args.out)
    scans = list(catalog())
    samples = [
        next(e for e, p in scans if e.protein == protein) for protein in PROTEINS
    ]
    folder = Path("data/calibration/methanol_calibration_Varian")
    write_csv(args.out / "methanol.csv", list(methanol(folder)))
    write_csv(
        args.out / "positions.csv",
        [r for e in samples for r in positions(e, args.repeats)],
    )
    if args.paired:
        write_csv(
            args.out / "heights.csv", list(heights(scans, args.repeats, args.paired))
        )


if __name__ == "__main__":
    main()
