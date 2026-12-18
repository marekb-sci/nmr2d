"""Cross position geometry with amplitude on independent full-scan Voigt mixtures."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks.endpoints import match_tracks
from benchmarks.trajectories import cases, simulate
from nmr_tracks import estimate
from nmr_tracks.artifacts import digest, output_directory, read_csv, write_csv
from nmr_tracks.prediction import retained_indices

AMPLITUDES = ("constant", "variable")
FITS = ("linear", "spline", "temporal")


def conditions():
    # Keep layout, noise, missing rows and mean height identical across scenarios.
    for case in cases():
        for amplitude in AMPLITUDES:
            yield {**case, "amplitude": amplitude}


def assess(example, result, confidence):
    keep = retained_indices(result, confidence)
    paths = result.coordinates()[keep]
    left, right = match_tracks(example.path, paths)
    expected = example.height[left]
    error = result.heights()[keep][right] - expected
    height_rms = np.sqrt(np.mean(error**2, axis=1))
    good = height_rms <= 0.1 * expected.mean(axis=1)
    return dict(
        true=len(example.path),
        predicted=len(paths),
        hits=len(left),
        height_hits=int(good.sum()),
    )


def run_case(job):
    case, args = job
    example = simulate(**case)
    rows = []
    for model, amplitude in product(FITS, AMPLITUDES):
        result = estimate(
            example.spectrum,
            case["profile"],
            weights=args.weights,
            flexible=model != "linear",
            trajectory_weights=args.trajectory_weights if model == "temporal" else None,
            constant_amplitude=amplitude == "constant",
        )
        rows.append(
            dict(
                **case,
                fit=model,
                fit_amplitude=amplitude,
                confidence=args.confidence,
                **assess(example, result, args.confidence),
            )
        )
    return rows


def summarize(rows):
    by_condition = defaultdict(list)
    for row in rows:
        key = row["curved"], row["amplitude"], row["fit"], row["fit_amplitude"]
        by_condition[key].append(row)
    for (curved, amp, fit, fit_amp), scans in by_condition.items():
        counts = {
            k: sum(int(r[k]) for r in scans)
            for k in ("true", "predicted", "hits", "height_hits")
        }
        hits, true, predicted = counts["hits"], counts["true"], counts["predicted"]
        yield dict(
            trajectory="curved" if str(curved) == "True" else "linear",
            amplitude=amp,
            fit=fit,
            fit_amplitude=fit_amp,
            scans=len(scans),
            **counts,
            precision=hits / max(1, predicted),
            recall=hits / true,
            f1=2 * hits / (true + predicted),
            joint_recall=counts["height_hits"] / true,
        )


def checkpoint(folder, rows):
    """A complete prefix of the job list survives an interrupted run."""
    tmp = folder / "scans.tmp"
    write_csv(tmp, rows)
    tmp.replace(folder / "scans.csv")


def previous_results(args, cases):
    """Resume only an identical matrix, cutoff and pair of checkpoints."""
    manifest = args.out / "settings.json"
    settings = dict(
        detector=digest(args.weights),
        temporal=digest(args.trajectory_weights),
        confidence=args.confidence,
        fits=list(product(FITS, AMPLITUDES)),
        cases=cases,
    )
    serialized = json.dumps(settings, indent=2) + "\n"
    if not args.resume:
        output_directory(args.out)
        manifest.write_text(serialized)
        return []
    if manifest.read_text() != serialized:
        raise ValueError(
            "The simulation settings or weights changed. Use a fresh --out"
        )
    path = args.out / "scans.csv"
    if not path.exists():
        return []
    rows = read_csv(path)
    width = len(settings["fits"])
    if len(rows) % width or len(rows) > len(cases) * width:
        raise ValueError("Incomplete checkpoint")
    for index, row in enumerate(rows):
        i, j = divmod(index, width)
        fit, amp = settings["fits"][j]
        expected = dict(
            **cases[i], fit=fit, fit_amplitude=amp, confidence=args.confidence
        )
        if any(str(value) != row[k] for k, value in expected.items()):
            raise ValueError(f"Unexpected checkpoint row {index + 1}")
    return rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument(
        "--resume", action="store_true", help="reuse a verified partial run"
    )
    cli.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    cli.add_argument(
        "--trajectory-weights",
        type=Path,
        default=Path("learning/temporal/trajectory.npz"),
    )
    cli.add_argument("--confidence", type=float, default=0.5)
    args = cli.parse_args(argv)
    if not 0 <= args.confidence < 1 or args.workers < 1:
        cli.error("Use a confidence in [0,1) and a positive worker count")
    cases = list(conditions())
    rows = previous_results(args, cases)
    done = len(rows) // (len(FITS) * len(AMPLITUDES))
    jobs = [(case, args) for case in cases[done:]]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for i, batch in enumerate(pool.map(run_case, jobs), done + 1):
            rows.extend(batch)
            if i % 8 == 0 or i == len(cases):
                checkpoint(args.out, rows)
                print(f"{i} / {len(cases)} synthetic scans", flush=True)
    write_csv(args.out / "summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    main()
