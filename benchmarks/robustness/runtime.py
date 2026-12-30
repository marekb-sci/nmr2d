"""Time the four paired inference settings and verify every unfiltered fit."""

import argparse
import os
import shlex
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

from benchmarks.robustness import fits, run, score
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest, output_directory, read_csv, write_csv

METHODS = ("previous", "balance-d", "balanced46-d", "previous46-h")
RECIPES = Path("docs/results/improvement/recipes/methods.csv")


def recipes(path):
    parser = argparse.ArgumentParser()
    fits.parameters(parser)
    rows = {r["name"]: r["arguments"] for r in read_csv(path)}
    return {
        name: fits.chosen(parser.parse_args(shlex.split(rows[name])))
        for name in METHODS
    }


def jobs(root, methods, *, reverse=False):
    """Use one worker per acquisition and rotate which method goes first."""
    index = 0
    for split in run.SPLITS:
        cases = run.experiments(split)
        for name, fit in methods.items():
            folder = root / split / name / "observed"
            plan = score.read_plan(folder, "observed", split, cases)
            if plan["settings"] != fit.settings():
                raise ValueError(f"Different inference settings for {folder}")
        for case in cases:
            start = index % len(METHODS)
            order = METHODS[start:] + METHODS[:start]
            if reverse:
                order = order[::-1]
            yield root / split, case, [(name, methods[name]) for name in order]
            index += 1


def measure(job):
    folder, case, methods = job
    spectrum = read_ft1(case.path / "test.ft1", "auto", carriers=case.carriers)
    rows = []
    with TemporaryDirectory() as temp:
        for i, (name, fit) in enumerate(methods, 1):
            start = process_time()
            run.observed(case, spectrum, fit, Path(temp))
            seconds = process_time() - start
            file = Path(f"{case.name}.json")
            expected = digest(folder / name / "observed" / file)
            if digest(Path(temp) / file) != expected:
                raise ValueError(f"Different fit for {name} on {case.name}")
            rows.append(
                dict(
                    experiment=case.name,
                    split=folder.name,
                    pairs=len(spectrum.signal),
                    method=name,
                    order=i,
                    cpu_seconds=seconds,
                    output_sha256=expected,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.DEFAULT)
    parser.add_argument("--recipes", type=Path, default=RECIPES)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--reverse", action="store_true", help="Reverse the fit order within each scan"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose a positive worker count")
    scenarios = list(jobs(args.root, recipes(args.recipes), reverse=args.reverse))
    rows = []
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn"), initializer=run.worker
    ) as pool:
        for i, batch in enumerate(pool.map(measure, scenarios), 1):
            rows.extend(batch)
            print(f"Verified {i}/{len(scenarios)} acquisitions", flush=True)
    output_directory(args.out)
    write_csv(args.out / "runtime.csv", rows)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
