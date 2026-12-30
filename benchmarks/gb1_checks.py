"""Probe intermediate positions and amplitude changes with measured GB1 rows."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from nmr_tracks import estimate, read_ft1
from nmr_tracks.artifacts import digest, output_directory, write_csv
from nmr_tracks.experiments import GB1_ROOT, read_catalog, stable_path
from nmr_tracks.pairing import assign, read_list
from nmr_tracks.prediction import (
    refinement_arguments,
    refinement_settings,
    retained_indices,
)

from .experimental import CONDITIONS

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


def starting_names(fit, starts, confidence=0.5):
    """Apply the same detection cutoff, spectral window and naming rule as pairing."""
    indices = retained_indices(fit, confidence)
    visible = {label: xy for label, xy in starts.items() if fit.spectrum.contains(xy)}
    matched = assign(fit.endpoints()[indices], visible)
    return {name: indices[match.index] for name, match in matched.items()}


def plateau_scores(fit, source, lists, confidence=0.5):
    """Keep the original identity through every increment of each interior step."""
    starts = lists[source[0]]
    names = starting_names(fit, starts, confidence)
    paths = fit.coordinates()
    for temp in np.unique(source)[1:-1]:
        rows = np.flatnonzero(source == temp)
        eligible = within = 0
        errors = []
        for label, target in lists[temp].items():
            if label not in starts or not all(
                fit.spectrum.contains(point) for point in (starts[label], target)
            ):
                continue
            eligible += 1
            if label in names:
                error = paths[names[label], rows] - target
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


def gain_score(original, altered, starts, gain, confidence=0.5):
    """Check that the two independent fits change in proportion to a known gain."""
    first = starting_names(original, starts, confidence)
    second = starting_names(altered, starts, confidence)
    paths, changed = original.coordinates(), altered.coordinates()
    expected = original.heights() * gain
    observed = altered.heights()
    errors = []
    same = recovered = 0
    for label, i in first.items():
        if label not in second:
            continue
        j = second[label]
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
    scans, trajectory, amplitude, options, confidence = job
    settings = dict(trajectory=trajectory, amplitude=amplitude)
    if scans[0].control:
        scan, source = stepped_scan(
            {e.start: read_ft1(e.path, carriers=e.carriers) for e in scans}
        )
        fraction = (source - source[0]) / (source[-1] - source[0])
        fit = estimate(scan, fraction=fraction, **options)
        lists = {e.start: read_list(stable_path(e, e.start)) for e in scans}
        return "stepped_controls", [
            dict(**settings, **row)
            for row in plateau_scores(fit, source, lists, confidence)
        ]

    (exp,) = scans
    scan = read_ft1(exp.path, carriers=exp.carriers)
    gain = 1 - 0.5 * np.sin(np.linspace(0, np.pi, len(scan.signal))) ** 2
    altered = replace(scan, signal=scan.signal * gain[:, None])
    original = estimate(scan, exp.profile, **options)
    changed = estimate(altered, exp.profile, **options)
    starts = read_list(stable_path(exp, exp.start))
    score = gain_score(original, changed, starts, gain, confidence)
    return "gain_recovery", [dict(**settings, experiment=exp.name, **score)]


def arguments(argv=None):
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
    parser.add_argument(
        "--curved-variable",
        action="store_true",
        help="evaluate only the curved, variable-height model",
    )
    parser.add_argument("--confidence", type=float, default=0.5)
    refinement_arguments(parser)
    args = parser.parse_args(argv)
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between zero and one")
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        options = refinement_settings(args)
    except ValueError as exc:
        parser.error(str(exc))
    if (
        not args.curved_variable
        and {"departure_ppm", "line_correction"} & options.keys()
    ):
        parser.error("Use --curved-variable with departure or line correction")
    return args, options


def main():
    args, overrides = arguments()
    conditions = [("curved", "variable")] if args.curved_variable else CONDITIONS
    catalog = read_catalog("gb1.csv", args.root)
    controls = sorted((e for e in catalog if e.control), key=lambda e: e.start)
    groups = [
        controls[i:j]
        for i in range(len(controls))
        for j in range(i + 3, len(controls) + 1)
    ]
    groups.extend([e] for e in catalog if not e.control)
    output_directory(args.out)
    manifest = dict(
        detector=digest(args.weights),
        temporal=digest(args.trajectory_weights),
        conditions=conditions,
        confidence=args.confidence,
        overrides=overrides,
        sources={e.name: digest(e.path / "test.ft1") for e in catalog},
        lists={e.name: digest(stable_path(e, e.start)) for e in catalog},
    )
    (args.out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = []
    for shape, height in conditions:
        options = dict(
            weights=args.weights, constant_amplitude=height == "constant", **overrides
        )
        if shape == "curved":
            options["trajectory_weights"] = args.trajectory_weights
        jobs.extend(
            (group, shape, height, options, args.confidence) for group in groups
        )
    tables = {"stepped_controls": [], "gain_recovery": []}
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        for table, rows in pool.map(_check, jobs):
            tables[table].extend(rows)
    for table, rows in tables.items():
        write_csv(args.out / f"{table}.csv", rows)
        print(f"{table} · {len(rows)} rows")


if __name__ == "__main__":
    main()
