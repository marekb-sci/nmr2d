"""Compare curve estimators on all experimental spectra without training on them."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nmr_tracks import estimate, read_ft1
from nmr_tracks.experiments import GB1_ROOT, read_catalog, stable_lists
from nmr_tracks.tables import metrics, summarize
from nmr_tracks.validation import masked_fits


def _evaluate(job):
    experiment, name, options = job
    scan = read_ft1(experiment.path, carriers=experiment.carriers)
    result = estimate(scan, experiment.profile, **options)
    error = 0
    for mask, prediction, _ in masked_fits(scan, result, 5):
        error += np.sum(abs(prediction - scan.signal[mask]) ** 2)
    score = 1 - error / np.sum(abs(scan.signal) ** 2)

    tables = summarize(experiment, result, stable_lists(experiment))
    interior = metrics(
        [r for r in tables.comparisons if r["target_c"] != experiment.hot]
    )
    summary = tables.summary
    return dict(
        experiment=experiment.name,
        protein=experiment.protein,
        control=experiment.control,
        method=name,
        tracks=summary["tracks"],
        eligible=summary["eligible"],
        within=summary["within"],
        intermediate_eligible=interior["eligible"],
        intermediate_within=interior["within"],
        moving_score=score,
    )


def aggregate(rows):
    """Pool reference counts and average signal scores with equal scan weights."""
    groups = {}
    for row in rows:
        for protein in (row["protein"], "all"):
            key = protein, row["control"], row["method"]
            groups.setdefault(key, []).append(row)
    for (protein, control, name), group in groups.items():
        counts = {
            key: sum(int(r[key]) for r in group)
            for key in (
                "tracks",
                "eligible",
                "within",
                "intermediate_eligible",
                "intermediate_within",
            )
        }
        yield dict(
            protein=protein,
            control=control,
            method=name,
            scans=len(group),
            **counts,
            mean_moving_score=round(
                np.mean([float(r["moving_score"]) for r in group]), 8
            ),
        )


def _write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    parser.add_argument(
        "--trajectory-weights",
        type=Path,
        default=Path("learning/temporal/trajectory.npz"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("runs/transfer"))
    args = parser.parse_args()
    options = dict(weights=args.weights, trajectory_weights=args.trajectory_weights)
    methods = {
        "endpoint": dict(weights=args.weights),
        "analytical": dict(flexible=True),
        "flexible": dict(weights=args.weights, flexible=True),
        "temporal": dict(**options, neural_only=True),
        "temporal_refined": options,
    }
    catalog = read_catalog("gb1.csv", GB1_ROOT) + read_catalog()
    jobs = [(exp, name, opts) for exp in catalog for name, opts in methods.items()]
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(_evaluate, jobs):
            rows.append(row)
            print(
                len(rows), "/", len(jobs), row["experiment"], row["method"], flush=True
            )
    _write(args.out / "transfer.csv", rows)
    _write(args.out / "transfer_groups.csv", list(aggregate(rows)))


if __name__ == "__main__":
    main()
