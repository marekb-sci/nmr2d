"""Hide entire quadrature pairs and predict the complex samples without lists."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from nmr_tracks import estimate, read_ft1
from nmr_tracks.artifacts import digest, read_csv, write_csv
from nmr_tracks.experiments import GB1_CARRIERS, is_calibrated_gb1, read_catalog
from nmr_tracks.prediction import select_tracks
from nmr_tracks.reconstruct import fitted_signal
from nmr_tracks.validation import held_out_pairs

from .experimental import CONDITIONS

FOLDS = 5
CUTOFF = 0.5


def holdout(spectrum, profile, options, folds=FOLDS):
    """Refit schedule, calibration, detections and curves on each observed subset."""
    for fold, mask in enumerate(held_out_pairs(spectrum, folds), 1):
        signal = spectrum.signal.copy()
        signal[mask] = 0
        fitted = estimate(replace(spectrum, signal=signal), profile, **options)
        tracks = select_tracks(fitted, CUTOFF)
        prediction = fitted_signal(fitted, tracks)[mask]
        target = spectrum.signal[mask]
        yield dict(
            fold=fold,
            withheld=len(mask),
            tracks=len(tracks),
            energy=float(np.sum(abs(target) ** 2)),
            error=float(np.sum(abs(prediction - target) ** 2)),
        )


def run_job(job):
    """Each acquisition and fit has an atomic cache entry, including input hashes."""
    exp, trajectory, amplitude, args = job
    source = exp.path / "test.ft1"
    carriers = GB1_CARRIERS if is_calibrated_gb1(source) else None
    scan = read_ft1(source, "auto", carriers=carriers)
    curved = trajectory == "curved"
    key = dict(
        experiment=exp.name,
        protein=exp.protein,
        control=exp.control,
        profile=exp.profile,
        mode=scan.mode,
        trajectory=trajectory,
        amplitude=amplitude,
        confidence=CUTOFF,
        sha256=digest(source),
        detector=digest(args.weights),
        temporal=digest(args.trajectory_weights) if curved else "",
    )
    cache = args.out / f"{trajectory}-{amplitude}" / exp.name / "folds.csv"
    if cache.exists():
        rows = read_csv(cache)
        if len(rows) != FOLDS or any(
            row[k] != str(value) for row in rows for k, value in key.items()
        ):
            raise ValueError(f"Different or incomplete inputs for {cache}")
        return rows
    options = dict(
        weights=args.weights,
        trajectory_weights=args.trajectory_weights if curved else None,
        flexible=curved,
        constant_amplitude=amplitude == "constant",
    )
    rows = [dict(**key, **fold) for fold in holdout(scan, exp.profile, options)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    write_csv(temporary, rows)
    temporary.replace(cache)
    return rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    cli.add_argument(
        "--trajectory-weights",
        type=Path,
        default=Path("learning/temporal/trajectory.npz"),
    )
    args = cli.parse_args(argv)
    if args.workers < 1:
        cli.error("--workers must be positive")
    scans = read_catalog() + read_catalog("gb1.csv")
    jobs = [(exp, *fit, args) for exp in scans for fit in CONDITIONS]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for i, batch in enumerate(pool.map(run_job, jobs), 1):
            rows.extend(batch)
            if i % 4 == 0:
                print(f"{i * FOLDS} / {len(jobs) * FOLDS} refits", flush=True)
    write_csv(args.out / "folds.csv", rows)


if __name__ == "__main__":
    main()
