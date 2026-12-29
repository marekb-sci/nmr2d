"""Test the profile adjustment by hiding a fifth of simulated observations."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import median

from ablations.run import output_hashes
from benchmarks.holdout import FOLDS
from benchmarks.robustness import fits, profiles, run, simulate
from nmr_learning.calibration import load_calibration
from nmr_tracks.artifacts import digest, output_directory, write_csv
from nmr_tracks.validation import held_out_pairs


def samples():
    """Use only the two development populations, before confirmation."""
    for case in simulate.cases("screen"):
        if case[3] == "complete":
            yield "calibrated", case
    for case in simulate.cases("stress"):
        yield "voigt", case


def evaluate(job):
    family, case, fit, policy = job
    spectrum, _, info = simulate.sample(case)
    fold = info["seed"] % FOLDS
    mask = list(held_out_pairs(spectrum, FOLDS))[fold]
    errors = profiles.trial(spectrum, info["profile"], fit, policy, mask)
    return dict(
        family=family,
        seed=info["seed"],
        profile=info["profile"],
        delay=spectrum.delay,
        missing=info.get("missing", False),
        fold=fold + 1,
        withheld=len(mask),
        **errors,
    )


def summarize(rows):
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        for trial in profiles.TRIALS:
            gains = [100 * (r["original"] - r[trial]) / r["energy"] for r in group]
            yield dict(
                family=family,
                trial=trial,
                scans=len(gains),
                improved=sum(x > 0 for x in gains),
                median_gain_pp=median(gains),
                worst_gain_pp=min(gains),
                best_gain_pp=max(gains),
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--policy", default="standard", choices=fits.policies([]))
    cli.add_argument("--workers", type=int, default=8)
    fits.parameters(cli)
    args = cli.parse_args()
    fit = fits.chosen(args)
    if fit.line_correction is not None:
        cli.error("Use an uncorrected fit for all paired trials")
    jobs = [(family, case, fit, args.policy) for family, case in samples()]
    sources = [
        *run.prediction_sources(),
        Path(__file__),
        Path(profiles.__file__),
        Path(simulate.__file__),
        Path("benchmarks/trajectories.py"),
        Path("benchmarks/synthetic.py"),
        Path("benchmarks/holdout.py"),
    ]
    plan = dict(
        settings=fit.settings(),
        policy=args.policy,
        trials=profiles.TRIALS,
        calibration=load_calibration().metadata("standalone"),
        cases=len(jobs),
        code={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sources},
    )
    output_directory(args.out)
    (args.out / "design.json").write_text(json.dumps(plan, indent=2) + "\n")
    rows = []
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn"), initializer=run.worker
    ) as pool:
        for i, row in enumerate(pool.map(evaluate, jobs), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i} / {len(jobs)}", flush=True)
    summary = list(summarize(rows))
    write_csv(args.out / "scans.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    (args.out / "completed.json").write_text(
        json.dumps(output_hashes(args.out), indent=2)
    )
    for row in summary:
        print(row["family"], row["trial"], row["improved"], row["median_gain_pp"])


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
