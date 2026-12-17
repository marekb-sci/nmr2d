"""Command line entry points for a single acquisition and the supplied data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import estimate, read_ft1
from .evaluation import write_evaluation
from .experiments import Experiment, read_catalog, stable_lists
from .references import read_list, stable_plane
from .tables import summarize, write_tables
from .validation import validate_signal
from .viewer import panel, stable_contours, write_viewer


def _options(parser, folds, drift):
    parser.add_argument(
        "--flexible",
        action="store_true",
        help="fit smooth per-peak H, N and nonnegative height curves in acquisition order",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="use a Colab-trained detector.npz for peak proposals",
    )
    parser.add_argument(
        "--trajectory-weights",
        type=Path,
        help="use a Colab-trained trajectory.npz for per-pair positions and heights "
        "with --weights (includes flexible refinement unless --neural-only)",
    )
    parser.add_argument(
        "--neural-only",
        action="store_true",
        help="use the network predictions directly, skipping physical refinement",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        help="override the CNN detection threshold chosen on synthetic validation scans",
    )
    parser.add_argument(
        "--h-drift-ppb",
        type=float,
        default=drift,
        help="extra ¹H export with drift removed in ppb/°C relative to 25 °C "
        "(default 5.95 for the ETH batch, 0 otherwise)",
    )
    parser.add_argument(
        "--out", type=Path, help="directory for CSV files and offline viewer"
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=folds,
        help=f"signal validation folds, 0 to disable (default {folds})",
    )
    parser.add_argument(
        "--h-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=(5.8, 11.5),
        help="proton window in ppm",
    )
    parser.add_argument(
        "--min-height",
        type=float,
        help="strength cutoff in noise units (analytical search 1.3, CNN refinement 0.7)",
    )
    parser.add_argument(
        "--no-auto-phase",
        action="store_true",
        help="skip quadrature balancing and rephasing",
    )


def parser():
    cli = argparse.ArgumentParser(
        prog="python -m nmr_tracks",
        description="Estimate peak motion in a temperature-varying HSQC",
    )
    tasks = cli.add_subparsers(dest="task", required=True)
    fit = tasks.add_parser("fit", help="analyze one experiment directory or test.ft1")
    fit.add_argument(
        "path", type=Path, help="directory with test.ft1 or the FT1 file itself"
    )
    fit.add_argument("--protein", default="sample")
    fit.add_argument(
        "--start",
        required=True,
        type=float,
        metavar="C",
        help="starting temperature in °C",
    )
    fit.add_argument(
        "--hot", required=True, type=float, metavar="C", help="hot temperature in °C"
    )
    fit.add_argument(
        "--mode",
        choices=["states", "echo", "rance-kay"],
        help="override acquisition metadata",
    )
    fit.add_argument(
        "--carriers",
        type=float,
        nargs=2,
        metavar=("H", "N"),
        help="override processed carrier labels in ppm for a common reference frame",
    )
    profile = fit.add_mutually_exclusive_group(required=True)
    profile.add_argument("--profile", choices=["linear", "exponential", "cycle"])
    profile.add_argument(
        "--temperatures",
        type=Path,
        help="text file with one temperature in °C per quadrature pair",
    )
    fit.add_argument(
        "--start-list", type=Path, help="assign names from this list after fitting"
    )
    fit.add_argument(
        "--hot-list", type=Path, help="compare against this list after fitting"
    )
    _options(fit, folds=0, drift=0.0)
    batch = tasks.add_parser(
        "batch", help="analyze the ETH experiments, or GB1 with --protein GB1"
    )
    batch.add_argument(
        "--root", type=Path, help="directory containing the catalog's experiments"
    )
    batch.add_argument(
        "--catalog", type=Path, help="defaults to experiments.csv or gb1.csv"
    )
    batch.add_argument("--workers", type=int, default=4, help="parallel experiments")
    batch.add_argument(
        "--protein", choices=["GB1", "GB3", "PDZ"], help="restrict to one protein"
    )
    _options(batch, folds=5, drift=None)
    return cli


def _fit(experiment, args, stable):
    batch = args.task == "batch"
    mode = None if batch else args.mode
    carriers = experiment.carriers if batch else args.carriers
    s = read_ft1(experiment.path, mode=mode, h_range=args.h_range, carriers=carriers)
    options = dict(
        auto_phase=not args.no_auto_phase,
        min_height=args.min_height,
        weights=args.weights,
        trajectory_weights=args.trajectory_weights,
        neural_only=args.neural_only,
        score_threshold=args.score_threshold,
        flexible=args.flexible,
    )
    if not batch and args.temperatures:
        temperatures = np.loadtxt(args.temperatures)
        options["fraction"] = (temperatures - args.start) / (args.hot - args.start)
    result = estimate(s, experiment.profile, **options)
    check = None
    if args.folds:
        check = validate_signal(s, result, folds=args.folds)
    if batch:
        references = stable_lists(experiment)
    else:
        references = {}
        if args.start_list:
            references[args.start] = read_list(args.start_list)
        if args.hot_list:
            references[args.hot] = read_list(args.hot_list)
    drift = args.h_drift_ppb
    if drift is None:
        drift = 0.0 if experiment.protein == "GB1" else 5.95
    tables = summarize(experiment, result, references, check, stable, drift)
    print(
        f"{experiment.name}  {len(tables.peaks)} tracks, {tables.summary['named']} named",
        flush=True,
    )
    return tables, panel(result, tables, references)


def _batch(args):
    runs = [
        r
        for r in read_catalog(args.catalog, args.root)
        if args.protein is None or r.protein == args.protein
    ]
    if not runs:
        raise ValueError("No matching experiments in the catalog")
    # These independent controls are used only for inspection and support flags.
    bank = {}
    contours = {}
    for exp in runs:
        if exp.control:
            spectrum = read_ft1(exp.path, h_range=args.h_range, carriers=exp.carriers)
            # Match the order of the half-dwell correction in master_script.com.
            early_phase = exp.protein == "PDZ" and spectrum.delay > 0
            plane = stable_plane(
                spectrum, remove_delay_first=early_phase, first_point=exp.first_point
            )
            bank.setdefault(exp.protein, {})[exp.start] = plane.maxima()
            contours[exp.name] = stable_contours(plane)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(
                _fit, exp, args, {} if exp.control else bank.get(exp.protein, {})
            )
            for exp in runs
        ]
        outputs = [job.result() for job in jobs]
    for tables, view in outputs:
        if tables.summary["control"]:
            view["contours"] = contours[tables.summary["experiment"]]
    return outputs


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        if args.task == "batch":
            if args.catalog == Path("gb1.csv") and args.protein is None:
                args.protein = "GB1"
            args.catalog = args.catalog or Path(
                "gb1.csv" if args.protein == "GB1" else "experiments.csv"
            )
        if args.neural_only and args.flexible:
            raise ValueError("--flexible requires refinement. Remove --neural-only")
        if args.trajectory_weights:
            if not args.weights:
                raise ValueError("--trajectory-weights requires --weights")
            if not args.trajectory_weights.is_file():
                raise ValueError(
                    f"No trajectory network found at {args.trajectory_weights}"
                )
        if args.weights is None and (
            args.neural_only or args.score_threshold is not None
        ):
            raise ValueError("--neural-only and --score-threshold require --weights")
        if args.weights and not args.weights.is_file():
            raise ValueError(f"No trained detector found at {args.weights}")
        if args.folds < 0 or args.folds == 1:
            raise ValueError("--folds must be zero or at least two")
        if args.h_drift_ppb is not None and not np.isfinite(args.h_drift_ppb):
            raise ValueError("--h-drift-ppb must be finite")
        if (args.weights or args.flexible) and args.out is None:
            if args.trajectory_weights:
                method = "temporal" if args.neural_only else "temporal_refined"
            elif args.flexible:
                method = "neural_flexible" if args.weights else "physics_flexible"
            else:
                method = "neural" if args.neural_only else "neural_refined"
            if args.task == "batch":
                name = args.protein or "batch"
            else:
                directory = args.path if args.path.is_dir() else args.path.parent
                name = directory.resolve().name
            args.out = Path("runs") / method / name
        if args.task == "batch":
            folder = args.out or (
                Path("runs") / args.protein if args.protein else Path("results")
            )
            outputs = _batch(args)
        else:
            if not np.isfinite([args.start, args.hot]).all() or args.hot <= args.start:
                raise ValueError("--hot must exceed --start")
            if args.hot_list and not args.start_list:
                raise ValueError("--hot-list needs --start-list for assignment")
            exp = Experiment(
                args.protein,
                args.path,
                args.profile or "provided",
                args.start,
                args.hot,
            )
            directory = args.path if args.path.is_dir() else args.path.parent
            folder = args.out or Path("runs") / directory.resolve().name
            outputs = [_fit(exp, args, {})]
        tables, panels = zip(*outputs, strict=True)
        write_tables(folder, tables)
        if args.task == "batch":
            write_evaluation(folder)
        write_viewer(folder, panels)
        print(f"Open {folder / 'index.html'}")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
