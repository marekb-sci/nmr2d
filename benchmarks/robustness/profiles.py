"""Test a small line-shape correction with all fitted trajectories held fixed."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from statistics import median

import numpy as np

from ablations.run import output_hashes, verify
from benchmarks.holdout import FOLDS
from benchmarks.robustness import fits, run
from benchmarks.snapshot import fingerprint
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest, output_directory, read_csv, write_csv
from nmr_tracks.profiles import corrections
from nmr_tracks.reconstruct import fitted_signal
from nmr_tracks.spectrum import Calibration
from nmr_tracks.validation import held_out_pairs

TRIALS = {
    "even-2": (True, 0.02),
    "even-6": (True, 0.06),
    "free-2": (False, 0.02),
    "free-6": (False, 0.06),
}


def correction(result, keep, symmetric, scale):
    """Report only the correction to the selected tracks in the original frame."""
    extra = np.zeros_like(result.prediction)
    fitted = corrections(result, scale, symmetric=symmetric)
    for (peak, _, update), retain in zip(fitted, keep, strict=True):
        if retain:
            extra[:, peak.window] += update
    cal = result.calibration
    return Calibration(1 / cal.ratio, -cal.phase).apply(extra)


def trial(s, profile, fit, policy, mask):
    """Hide a group of pairs before estimating any fitted quantity."""
    signal = s.signal.copy()
    signal[mask] = 0
    result = fit(replace(s, signal=signal), profile)
    quality = list(fits.evidence(result))
    keep = fits.policies(quality)[policy]
    tracks = [t for t, ok in zip(quality, keep, strict=True) if ok]
    predicted = fitted_signal(result, tracks)[mask]
    target = s.signal[mask]
    row = dict(
        inputs=fingerprint(mask, signal, target),
        energy=float(np.sum(abs(target) ** 2)),
        original=float(np.sum(abs(predicted - target) ** 2)),
    )
    for name, (symmetric, scale) in TRIALS.items():
        change = correction(result, keep, symmetric, scale)
        row[name] = float(np.sum(abs(predicted + change[mask] - target) ** 2))
    return row


def evaluate(task):
    exp, fit, policy = task
    s = read_ft1(exp.path / "test.ft1", "auto", carriers=exp.carriers)
    rows = []
    for fold, mask in enumerate(held_out_pairs(s, FOLDS), 1):
        errors = trial(s, exp.profile, fit, policy, mask)
        row = dict(experiment=exp.name, control=exp.control, fold=fold, **errors)
        rows.append(row)
    return rows


def summarize(rows, cases):
    for exp in cases:
        held = [r for r in rows if r["experiment"] == exp.name]
        if sorted(int(r["fold"]) for r in held) != list(range(1, FOLDS + 1)):
            raise ValueError(f"Incomplete or repeated folds for {exp.name}")

        def total(key):
            return sum(float(row[key]) for row in held)

        original = total("original")
        energy = total("energy")
        yield dict(
            experiment=exp.name,
            control=exp.control,
            original=100 * (1 - original / energy),
            **{name: 100 * (original - total(name)) / energy for name in TRIALS},
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--name", required=True)
    cli.add_argument("--policy", default="standard", choices=fits.policies([]))
    cli.add_argument("--workers", type=int, default=12)
    fits.parameters(cli)
    args = cli.parse_args()
    fit = fits.chosen(args)
    if fit.line_correction is not None:
        cli.error("Use an uncorrected baseline for the profile comparison")
    cases = run.experiments("development")
    base = args.root / "development" / args.name / "hidden"
    verify(base)
    previous = json.loads((base / "design.json").read_text())
    if previous["settings"] != fit.settings():
        raise ValueError("The reference refits used different settings")
    reference = {
        (r["experiment"], int(r["fold"])): r
        for r in read_csv(base / "folds.csv")
        if r["policy"] == args.policy
    }
    out = args.root / "profiles" / args.name / args.policy
    output_directory(out)
    plan = run.design(fit, "development", "profiles", cases)
    plan.update(policy=args.policy, trials=TRIALS, script_sha256=digest(Path(__file__)))
    (out / "design.json").write_text(json.dumps(plan, indent=2) + "\n")
    jobs = [(e, fit, args.policy) for e in cases]
    rows = []
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn"), initializer=run.worker
    ) as pool:
        for i, batch in enumerate(pool.map(evaluate, jobs), 1):
            for r in batch:
                old = reference[r["experiment"], r["fold"]]
                if old["inputs"] != r["inputs"] or float(old["error"]) != r["original"]:
                    raise ValueError(f"Different baseline for {r['experiment']}")
            rows.extend(batch)
            if i % 5 == 0 or i == len(cases):
                print(f"{i} / {len(cases)}", flush=True)
    scans = list(summarize(rows, cases))
    write_csv(out / "folds.csv", rows)
    write_csv(out / "scans.csv", scans)
    (out / "completed.json").write_text(json.dumps(output_hashes(out), indent=2))
    for control in (False, True):
        for name in TRIALS:
            gains = [r[name] for r in scans if r["control"] == control]
            print(
                "control" if control else "moving",
                name,
                median(gains),
                min(gains),
                sum(g > 0 for g in gains),
            )


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
