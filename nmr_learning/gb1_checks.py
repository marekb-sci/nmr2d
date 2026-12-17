"""Probe intermediate positions and amplitude changes with measured GB1 rows."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from nmr_tracks import estimate, read_ft1
from nmr_tracks.experiments import GB1_ROOT, read_catalog, stable_lists
from nmr_tracks.references import assign, in_window

TOLERANCE = (0.020, 0.150)


def stepped_scan(controls):
    """Take pair j from the j-th delay of exactly one stable scan."""
    temperatures = sorted(controls)
    if len(temperatures) < 3:
        raise ValueError("An interior plateau requires at least three controls")
    base = controls[temperatures[0]]
    n = len(base.signal)
    if n < len(temperatures):
        raise ValueError("Fewer increments than temperatures")
    source = np.array(temperatures)[np.arange(n) * len(temperatures) // n]
    signal = np.empty_like(base.signal)
    for temp, scan in controls.items():
        if scan.signal.shape != signal.shape or any(
            getattr(scan, k) != getattr(base, k)
            for k in ("delay", "n_sw", "n_carrier", "n_step", "h_left", "h_step")
        ):
            raise ValueError("Stable spectra must share both frequency and delay grids")
        rows = source == temp
        signal[rows] = scan.signal[rows]
    # Each source was already scaled by its own noise estimate.
    return replace(base, signal=signal, noise=1.0), source


def plateau_scores(fit, source, lists):
    """Keep the original identity through every increment of each interior step."""
    starts = lists[source[0]]
    names = assign(fit.endpoints(), starts)
    paths = fit.coordinates()
    for temp in np.unique(source)[1:-1]:
        rows = np.flatnonzero(source == temp)
        eligible = within = 0
        errors = []
        for label, target in lists[temp].items():
            if label not in starts or not all(
                in_window(point, fit.spectrum) for point in (starts[label], target)
            ):
                continue
            eligible += 1
            if label in names:
                error = paths[names[label].index, rows] - target
                within += int(np.all(abs(error) <= TOLERANCE))
                errors.append(np.sqrt(np.mean(error**2, axis=0)))
        h, n = np.median(errors, axis=0) if errors else (None, None)
        yield dict(
            start_c=source[0],
            hot_c=source[-1],
            interior_c=temp,
            first_increment=rows[0],
            last_increment=rows[-1],
            eligible=eligible,
            assigned=len(errors),
            within_all_increments=within,
            median_rms_h=h,
            median_rms_n=n,
        )


def gain_score(original, altered, starts, gain):
    """Check that the two independent fits change in proportion to a known gain."""
    first = assign(original.endpoints(), starts)
    second = assign(altered.endpoints(), starts)
    paths, changed = original.coordinates(), altered.coordinates()
    expected = original.heights() * gain
    observed = altered.heights()
    errors = []
    same = recovered = 0
    for label, match in first.items():
        if label not in second:
            continue
        i, j = match.index, second[label].index
        close = np.all(abs(paths[i] - changed[j]) <= TOLERANCE)
        same += int(close)
        rms = np.sqrt(np.mean((observed[j] - expected[i]) ** 2))
        relative = rms / max(expected[i].mean(), 1e-12)
        errors.append(relative)
        recovered += int(close and relative <= 0.10)
    return dict(
        named=len(first),
        rematched=len(errors),
        positions_within=same,
        positions_and_height_within=recovered,
        median_relative_height_rms=np.median(errors) if errors else None,
    )


def _check(job):
    scans, method, options = job
    if scans[0].control:
        scan, source = stepped_scan(
            {e.start: read_ft1(e.path, carriers=e.carriers) for e in scans}
        )
        fraction = (source - source[0]) / (source[-1] - source[0])
        fit = estimate(scan, fraction=fraction, **options)
        lists = {e.start: stable_lists(e)[e.start] for e in scans}
        return "stepped_controls", [
            dict(method=method, **row) for row in plateau_scores(fit, source, lists)
        ]

    (exp,) = scans
    scan = read_ft1(exp.path, carriers=exp.carriers)
    gain = 1 - 0.5 * np.sin(np.linspace(0, np.pi, len(scan.signal))) ** 2
    altered = replace(scan, signal=scan.signal * gain[:, None])
    original = estimate(scan, exp.profile, **options)
    changed = estimate(altered, exp.profile, **options)
    score = gain_score(original, changed, stable_lists(exp)[exp.start], gain)
    return "gain_recovery", [dict(method=method, experiment=exp.name, **score)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=GB1_ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/gb1"))
    parser.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    parser.add_argument(
        "--trajectory-weights",
        type=Path,
        default=Path("learning/temporal/trajectory.npz"),
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    catalog = read_catalog("gb1.csv", args.root)
    controls = sorted((e for e in catalog if e.control), key=lambda e: e.start)
    groups = [
        controls[i:j]
        for i in range(len(controls))
        for j in range(i + 3, len(controls) + 1)
    ]
    groups.extend([e] for e in catalog if not e.control)
    methods = {
        "endpoint": dict(weights=args.weights),
        "temporal_refined": dict(
            weights=args.weights, trajectory_weights=args.trajectory_weights
        ),
    }
    jobs = [(g, name, opts) for g in groups for name, opts in methods.items()]
    tables = {"stepped_controls": [], "gain_recovery": []}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for table, rows in pool.map(_check, jobs):
            tables[table].extend(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for table, rows in tables.items():
        with (args.out / f"{table}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
