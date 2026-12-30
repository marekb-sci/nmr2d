"""Fit FT1 trajectories and optionally name them from an initial peak list."""

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

from nmr_tracks.artifacts import output_directory, write_csv
from nmr_tracks.experiments import read_catalog, stable_path
from nmr_tracks.prediction import (
    predict_scan,
    refinement_arguments,
    refinement_settings,
)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("ft1", type=Path, nargs="?", help="FT1 file or scan directory")
    source.add_argument(
        "--catalog", type=Path, action="append", help="repeat for multiple catalogs"
    )
    cli.add_argument("--root", type=Path, help="override the catalog's data root")
    cli.add_argument("--workers", type=int, default=1, help="parallel catalog scans")
    names = cli.add_mutually_exclusive_group()
    names.add_argument(
        "--start-list",
        "--initial-list",
        type=Path,
        metavar="FILE",
        help="name a single scan using assigned Sparky peaks at the initial condition",
    )
    names.add_argument(
        "--catalog-start-lists",
        action="store_true",
        help="name each catalog scan using just its own starting-temperature list",
    )
    cli.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for raw or paired predictions",
    )
    cli.add_argument(
        "--trajectory",
        choices=("linear", "curved"),
        default="curved",
        help="position model in the common motion coordinate (default curved)",
    )
    cli.add_argument(
        "--amplitude",
        choices=("constant", "variable"),
        default="variable",
        help="one height per track or varying height (default variable)",
    )
    cli.add_argument(
        "--physics", action="store_true", help="analytical search, no checkpoints"
    )
    optimization = cli.add_mutually_exclusive_group()
    optimization.add_argument(
        "--neural-only",
        action="store_true",
        help="export the neural estimates before signal refinement",
    )
    optimization.add_argument(
        "--fixed-candidates",
        action="store_true",
        help="fit the direct neural candidates without adding, removing or reordering them",
    )
    cli.add_argument(
        "--no-temporal",
        action="store_true",
        help="fit curves after neural detection without a temporal network",
    )
    cli.add_argument(
        "--position-points",
        type=int,
        help="number of cubic spline control points per position coordinate",
    )
    refinement_arguments(cli)
    cli.add_argument(
        "--min-height",
        type=float,
        help="positive height cutoff for the signal fit in noise units",
    )
    cli.add_argument(
        "--weights",
        type=Path,
        help="detector checkpoint (default learning/detector.npz)",
    )
    cli.add_argument(
        "--trajectory-weights", type=Path, help="temporal checkpoint for curved fits"
    )
    cli.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="strict lower bound for neural scores",
    )
    cli.add_argument(
        "--min-bend-hz", type=float, default=0, help="minimum geometric RMS bend"
    )
    cli.add_argument(
        "--mode", choices=("auto", "states", "echo", "rance-kay"), default="auto"
    )
    schedule = cli.add_mutually_exclusive_group()
    schedule.add_argument(
        "--profile",
        choices=("auto", "linear", "exponential", "cycle"),
        help="heating schedule, defaults to catalog entry or auto for a single scan",
    )
    schedule.add_argument(
        "--temperatures",
        type=Path,
        help="one measured temperature per pair for a single scan",
    )
    cli.add_argument("--start", type=float, help="starting °C for --temperatures")
    cli.add_argument("--hot", type=float, help="hot °C for --temperatures")
    cli.add_argument(
        "--h-range", type=float, nargs=2, metavar=("LOW", "HIGH"), default=(5.8, 11.5)
    )
    frame = cli.add_mutually_exclusive_group()
    frame.add_argument("--carriers", type=float, nargs=2, metavar=("H", "N"))
    frame.add_argument(
        "--header-carriers", action="store_true", help="disable audited GB1 calibration"
    )
    return cli


def catalog_scan(exp, args):
    start = stable_path(exp, exp.start) if args.catalog_start_lists else None
    return predict_scan(exp.path, args.out / exp.name, args, exp, start_list=start)


def run(args):
    refinement_settings(args)
    if args.line_correction is not None and (
        args.trajectory != "curved" or args.neural_only
    ):
        raise ValueError("--line-correction requires curved signal refinement")
    if args.physics and args.score_threshold is not None:
        raise ValueError("--score-threshold requires neural detection")
    if args.residual_threshold is not None and (
        args.physics or args.neural_only or args.fixed_candidates
    ):
        raise ValueError("--residual-threshold requires a neural residual search")
    if args.departure_ppm is not None and (
        args.trajectory != "curved" or args.neural_only
    ):
        raise ValueError("--departure-ppm requires curved signal refinement")
    if not 0 <= args.confidence < 1:
        raise ValueError("--confidence must be in [0, 1)")
    if not 0 <= args.min_bend_hz < float("inf"):
        raise ValueError("--min-bend-hz must be finite and nonnegative")
    if args.physics and (args.weights or args.trajectory_weights):
        raise ValueError("--physics cannot use neural weights")
    if (args.neural_only or args.fixed_candidates) and (
        args.physics or args.amplitude == "constant" or args.min_height is not None
    ):
        raise ValueError(
            "Direct and fixed-candidate runs require neural detection and unconstrained heights"
        )
    if args.no_temporal and (
        args.trajectory != "curved"
        or args.physics
        or args.neural_only
        or args.fixed_candidates
        or args.trajectory_weights
    ):
        raise ValueError(
            "--no-temporal requires a curved neural fit without temporal weights"
        )
    if args.position_points is not None and (
        args.trajectory != "curved" or args.neural_only
    ):
        raise ValueError("--position-points requires curved signal refinement")
    if args.min_height is not None and not 0 < args.min_height < float("inf"):
        raise ValueError("--min-height must be finite and positive")
    if args.trajectory == "linear" and args.trajectory_weights:
        raise ValueError("Temporal weights require --trajectory curved")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.temperatures:
        if not args.ft1:
            raise ValueError("--temperatures requires a single acquisition")
        if (
            args.start is None
            or args.hot is None
            or not math.isfinite(args.start)
            or not math.isfinite(args.hot)
            or args.hot <= args.start
        ):
            raise ValueError(
                "Supply finite --start and --hot temperatures with --start < --hot"
            )
    elif args.start is not None or args.hot is not None:
        raise ValueError("--start and --hot specify the scale of --temperatures")
    if args.ft1:
        if args.root:
            raise ValueError("--root is only used with --catalog")
        if args.catalog_start_lists:
            raise ValueError("--catalog-start-lists requires --catalog")
        if args.start_list and not args.start_list.is_file():
            raise ValueError(f"Missing starting list {args.start_list}")
        output_directory(args.out, args.ft1)
        predict_scan(args.ft1, args.out, args, start_list=args.start_list)
        return
    if args.start_list:
        raise ValueError(
            "Use --start-list with one FT1 or --catalog-start-lists with --catalog"
        )
    scans = [exp for path in args.catalog for exp in read_catalog(path, args.root)]
    if not scans or len({exp.name for exp in scans}) != len(scans):
        raise ValueError("Catalogs must identify distinct scans")
    for exp in scans:
        if (
            Path(exp.name).parts != (exp.protein, exp.path.name)
            or ".." in Path(exp.name).parts
        ):
            raise ValueError(f"Invalid experiment name {exp.name}")
        if args.catalog_start_lists:
            start = stable_path(exp, exp.start)
            if not start.is_file():
                raise ValueError(f"Missing starting list for {exp.name} at {start}")
    output_directory(args.out)
    if args.workers == 1:
        rows = [catalog_scan(exp, args) for exp in scans]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(partial(catalog_scan, args=args), scans))
    write_csv(args.out / "scans.csv", rows)


def main(argv=None):
    cli = parser()
    try:
        run(cli.parse_args(argv))
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
