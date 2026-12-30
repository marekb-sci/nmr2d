"""Cross position geometry with amplitude on independent full-scan Voigt mixtures."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks.endpoints import match_tracks, position_hits
from benchmarks.trajectories import cases, simulate
from nmr_learning.matching import match_starts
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


def counts(paths, heights, truth, spectrum=None):
    """Score full truth and, when available, the incomplete starting list separately."""
    left, right = match_tracks(truth.path, paths)
    hits = position_hits(truth.path[left], paths[right]).all(axis=1)
    expected = truth.height[left[hits]]
    error = heights[right[hits]] - expected
    height_rms = np.sqrt(np.mean(error**2, axis=1))
    good = height_rms <= 0.1 * expected.mean(axis=1)
    row = dict(
        matching="start_only",
        true=len(truth.path),
        predicted=len(paths),
        assigned=len(left),
        hits=int(hits.sum()),
        height_hits=int(good.sum()),
    )
    if hasattr(truth, "named"):
        # Match the list afresh. An unlisted truth must never consume a candidate.
        index = np.flatnonzero(truth.named)
        # Match the precision of the SPARKY lists written by the generator.
        starts = truth.path[index, 0].round(8)
        if spectrum is not None:
            visible = np.array([spectrum.contains(p) for p in starts], dtype=bool)
            starts, index = starts[visible], index[visible]
        labels, tracks, _ = match_starts(starts, paths[:, 0])
        correct = position_hits(truth.path[index[labels]], paths[tracks])
        row.update(
            listed=len(index),
            listed_assigned=len(labels),
            listed_hits=int(correct.all(axis=1).sum()),
        )
    else:
        # The independent Voigt challenge supplies a complete reference list.
        row.update(
            listed=len(truth.path), listed_assigned=len(left), listed_hits=row["hits"]
        )
    return row


def assess(example, result, confidence):
    keep = retained_indices(result, confidence)
    return counts(
        result.coordinates()[keep], result.heights()[keep], example, result.spectrum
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


def pooled(rows):
    """Keep archived whole-path matching results separate from frozen names."""
    rules = {r.get("matching") for r in rows}
    if len(rules) != 1:
        raise ValueError("Cannot pool different matching rules")
    keys = ["true", "predicted", "hits", "height_hits"]
    if rules == {"start_only"}:
        keys += ["assigned", "listed", "listed_assigned", "listed_hits"]
    counts = {k: sum(int(r[k]) for r in rows) for k in keys}
    hits, true, predicted = counts["hits"], counts["true"], counts["predicted"]
    result = dict(
        scans=len(rows),
        **counts,
        precision=hits / max(1, predicted),
        recall=hits / true,
        f1=2 * hits / (true + predicted),
        joint_recall=counts["height_hits"] / true,
    )
    if "listed" in counts:
        total = counts["listed"]
        result.update(
            matching="start_only",
            listed_coverage=counts["listed_assigned"] / total if total else None,
            listed_recall=counts["listed_hits"] / total if total else None,
        )
    return result


def summarize(rows):
    by_condition = defaultdict(list)
    for row in rows:
        key = row["curved"], row["amplitude"], row["fit"], row["fit_amplitude"]
        by_condition[key].append(row)
    for (curved, amp, fit, fit_amp), scans in by_condition.items():
        yield dict(
            trajectory="curved" if str(curved) == "True" else "linear",
            amplitude=amp,
            fit=fit,
            fit_amplitude=fit_amp,
            **pooled(scans),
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
        matching="start_only",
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
