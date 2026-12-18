"""Fit the four fixed-network settings and two analytical baselines on 40 scans."""

import argparse
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

CONDITIONS = tuple(product(("linear", "curved"), ("constant", "variable")))
BASELINES = ("linear", "curved")


def run(root, workers, *, physics_only=False):
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )

    def execute(script, *args):
        subprocess.run([sys.executable, script, *args], env=env, check=True)

    def fit(trajectory, amplitude, *, physics=False):
        prefix = "physics-" if physics else ""
        folder = root / f"{prefix}{trajectory}-{amplitude}"
        raw, paired = folder / "raw", folder / "paired"
        print(f"Fitting {folder.name}", flush=True)
        execute(
            "predict.py",
            "--catalog",
            "experiments.csv",
            "--catalog",
            "gb1.csv",
            "--trajectory",
            trajectory,
            "--amplitude",
            amplitude,
            "--workers",
            str(workers),
            "--out",
            raw,
            *(["--physics"] if physics else []),
        )
        execute("pair.py", raw, "--out", paired)
        execute("evaluate.py", paired, "--out", folder / "evaluation")

    if not physics_only:
        for trajectory, amplitude in CONDITIONS:
            fit(trajectory, amplitude)
    for trajectory in BASELINES:
        fit(trajectory, "variable", physics=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument(
        "--physics-only",
        action="store_true",
        help="run just the two fits that need no weights",
    )
    args = cli.parse_args()
    run(args.out, args.workers, physics_only=args.physics_only)
