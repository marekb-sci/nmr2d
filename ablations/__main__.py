"""Plan, prepare and evaluate matched component studies."""

import argparse
import os
from pathlib import Path

from .design import STUDIES, comparisons, models


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", help="show model pairs without running them")
    prepare = actions.add_parser("prepare", help="package matched Colab jobs offline")
    run = actions.add_parser("run", help="generate one complete set of model results")
    report = actions.add_parser("summarize", help="audit and compare existing results")
    for action in (plan, prepare, run):
        action.add_argument(
            "--study",
            action="append",
            choices=STUDIES,
            help="repeat to share baselines across studies",
        )
    for action in (prepare, run, report):
        action.add_argument("--out", type=Path, required=True)
    for action in (prepare, run):
        action.add_argument(
            "--replicate",
            type=int,
            default=0,
            help="index of a matched retraining replicate",
        )
    run.add_argument(
        "--dataset", choices=("measured", "synthetic", "signal"), required=True
    )
    run.add_argument("--workers", type=int, default=1)
    run.add_argument(
        "--trained", type=Path, help="directory with completed matched Colab jobs"
    )
    run.add_argument(
        "--resume", action="store_true", help="reuse complete models from this run"
    )
    report.add_argument("root", type=Path, help="run directory containing study.json")
    args = cli.parse_args(argv)
    try:
        if args.action == "summarize":
            from .summary import summarize

            summarize(args.root, args.out)
            return
        if args.action == "plan":
            for pair in comparisons(args.study or STUDIES):
                print(
                    f"{pair['study']:14} {pair['before']:20} → {pair['after']:18} {pair['factor']}"
                )
            return
        if args.action == "prepare":
            from .training import prepare as package

            chosen = models(comparisons(args.study or ["features", "size"]))
            package(chosen, args.out, args.replicate)
            return

        from .run import run as execute

        pairs = list(comparisons(args.study or ["optimization"]))
        execute(
            pairs,
            args.dataset,
            args.out,
            workers=args.workers,
            trained=args.trained,
            replicate=args.replicate,
            resume=args.resume,
        )
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
