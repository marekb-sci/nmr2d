"""Predict curved ¹H–¹⁵N peak trajectories and heights from a single NMRPipe FT1."""

import argparse
import csv
import json
import os
from importlib.resources import as_file, files
from pathlib import Path

# Match predict.py and the benchmark workers. Parallel reductions can shift
# the last digits of overlapping peaks. Set these before NumPy or PyTorch loads.
# ruff: noqa: E402
CPU_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
}
if __name__ == "__main__":
    os.environ.update(CPU_ENV)

import numpy as np

from nmr_tracks import estimate, read_ft1
from nmr_tracks.artifacts import digest
from nmr_tracks.experiments import GB1_CARRIERS, is_calibrated_gb1
from nmr_tracks.pairing import name_tracks, read_list
from nmr_tracks.prediction import (
    refinement_arguments,
    refinement_settings,
    select_tracks,
)
from nmr_tracks.reconstruct import reconstruct, requested_frames
from nmr_viewer import quicklook
from nmr_viewer.guide import write_guide
from nmr_viewer.shifts import SCORE, confidence_option
from nmr_viewer.viewer import scan_panel, write_viewer


def bundled_defaults():
    """Only the portable archive can supply model-specific fit defaults."""
    if Path(__file__).resolve().parent.is_dir():
        return {}
    settings = files("nmr_viewer") / "fit.json"
    return (
        json.loads(settings.read_text(encoding="utf-8")) if settings.is_file() else {}
    )


def parser(defaults=None):
    defaults = defaults or {}
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_argument("ft1", type=Path, help="direct-real, indirect-complex FT1 file")
    cli.add_argument(
        "start_list", type=Path, nargs="?", help="optional SPARKY starting list"
    )
    cli.add_argument(
        "hot_list", type=Path, nargs="?", help="optional later list for comparison only"
    )
    cli.add_argument(
        "--start-list",
        "--initial-list",
        dest="start_file",
        type=Path,
        metavar="FILE",
        help="name tracks from a starting SPARKY list, also accepted as start_list",
    )
    cli.add_argument(
        "--hot-list",
        dest="target_file",
        type=Path,
        metavar="FILE",
        help="compare the frozen names with a later list, also accepted as hot_list",
    )
    cli.add_argument(
        "--out", type=Path, help="output directory (default beside the FT1)"
    )
    cli.add_argument(
        "--reconstruct",
        action="store_true",
        help="also save the fitted acquisition, FT2 snapshots and Sparky lists",
    )
    cli.add_argument(
        "--frames",
        metavar="auto|all|I,J,...",
        help="choose FT2 snapshot increments, zero-based (implies --reconstruct)",
    )
    confidence_option(cli, defaults.get("confidence", SCORE))
    refinement_arguments(cli)
    cli.add_argument(
        "--standard-fit",
        action="store_true",
        help="ignore bundled fit defaults and keep the same network weights",
    )
    if defaults:
        cli.set_defaults(**defaults)
        switches = []
        for key, value in defaults.items():
            switch = "  --" + key.replace("_", "-")
            if value is not True:
                values = value if isinstance(value, list) else [value]
                switch += " " + " ".join(map(str, values))
            switches.append(switch)
        cli.epilog = "Bundled fit defaults\n" + "\n".join(switches)
    cli.add_argument(
        "--min-bend-hz",
        type=float,
        default=0.0,
        help="minimum RMS distance to the best straight line in the H/N plane (default 0)",
    )
    cli.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "states", "echo", "rance-kay"],
        help="quadrature convention (default inferred from positive peaks)",
    )
    cli.add_argument(
        "--profile",
        default="auto",
        choices=["auto", "linear", "exponential", "cycle"],
        help="common motion profile (default inferred from proton motion)",
    )
    frame = cli.add_mutually_exclusive_group()
    frame.add_argument(
        "--carriers",
        type=float,
        nargs=2,
        metavar=("H", "N"),
        help="override both FT1 carrier labels in ppm, e.g. 4.773 117.897 for GB1",
    )
    frame.add_argument(
        "--header-carriers",
        action="store_true",
        help="use header labels even for the known GB1 scans",
    )
    cli.add_argument(
        "--h-range",
        type=float,
        nargs=2,
        default=(5.8, 11.5),
        metavar=("LOW", "HIGH"),
        help="proton window in ppm (default 5.8 to 11.5)",
    )
    return cli


def models():
    """Find both checkpoints relative to this script or inside the portable app."""
    root = Path(__file__).resolve().parent
    if root.is_dir():
        directory = root.parent / "learning"
        return directory / "detector.npz", directory / "temporal" / "trajectory.npz"
    directory = files("nmr_learning")
    return directory / "detector.npz", directory / "trajectory.npz"


def predict(spectrum, profile="auto", **settings):
    detector, temporal = models()
    with as_file(detector) as weights, as_file(temporal) as trajectory:
        return estimate(
            spectrum,
            profile,
            weights=weights,
            trajectory_weights=trajectory,
            **settings,
        )


def select(result, confidence, min_bend, starts, targets, *, experiment=None):
    tracks = select_tracks(result, confidence, min_bend)
    tracks, annotations = name_tracks(result.spectrum, tracks, starts)
    ambiguous = {a["assignment"] for a in annotations if a["ambiguous"]}
    for track in tracks:
        label = track["assignment"]
        refs = [[0, *starts[label]]] if label else []
        if label in ambiguous:
            track["flags"] = (track["flags"] + "|ambiguous_assignment").lstrip("|")
        if targets and label in targets and result.spectrum.contains(targets[label]):
            refs.append([result.hot_index, *targets[label]])
        h, n = track["h"], track["n"]
        hot = result.hot_index
        track.update(
            refs=refs,
            h_start=h[0],
            n_start=n[0],
            h_hot=h[hot],
            n_hot=n[hot],
            delta_h=h[hot] - h[0],
            delta_n=n[hot] - n[0],
        )
    comparison = quicklook.compare_tracks(
        result, tracks, annotations, targets, confidence, experiment
    )
    return tracks, comparison


def write_curves(folder, result, tracks):
    """Write all increments in acquisition order, retaining the original track IDs."""
    fields = ["track", "assignment", "neural_score", "bend_rms_hz"]
    samples = [
        "increment",
        "measured",
        "t1_s",
        "fraction",
        "h_ppm",
        "n_ppm",
        "height_noise_units",
    ]
    spectrum = result.spectrum
    measured = np.any(spectrum.signal, axis=1)
    times = spectrum.t1
    with (folder / "trajectories.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields + samples)
        for track in tracks:
            key = [track[field] for field in fields]
            for j, g in enumerate(result.schedule.fraction):
                writer.writerow(
                    [
                        *key,
                        j,
                        measured[j],
                        times[j],
                        g,
                        track["h"][j],
                        track["n"][j],
                        track["height"][j],
                    ]
                )


def run(args, *, experiment=None):
    settings = refinement_settings(args)
    if not args.ft1.is_file():
        raise ValueError(f"Expected an FT1 file at {args.ft1}")
    if not 0 <= args.confidence < 1:
        raise ValueError("--confidence must be in [0, 1)")
    if not np.isfinite(args.min_bend_hz) or args.min_bend_hz < 0:
        raise ValueError("--min-bend-hz must be finite and nonnegative")
    if (args.start_list and args.start_file) or (args.hot_list and args.target_file):
        raise ValueError("Supply each list once, by position or by option")
    start = args.start_list or args.start_file
    target = args.hot_list or args.target_file
    if target and not start:
        raise ValueError("A later comparison requires a starting list")
    starts = read_list(start) if start else {}
    targets = read_list(target) if target else None
    carriers = args.carriers
    if carriers is None and not args.header_carriers and is_calibrated_gb1(args.ft1):
        carriers = GB1_CARRIERS
        print(f"Using audited GB1 carriers {carriers[0]} and {carriers[1]} ppm")
    s = read_ft1(args.ft1, args.mode, args.h_range, carriers=carriers)
    export = args.reconstruct or args.frames is not None
    frames = requested_frames(args.frames, len(s.signal))
    suffix = "_reconstructed" if export else "_trajectories"
    folder = args.out or args.ft1.with_name(args.ft1.stem + suffix)
    print(f"Fitting {len(s.signal)} increments on CPU · {s.mode}", flush=True)
    result = predict(s, args.profile, **settings)
    tracks, comparison = select(
        result,
        args.confidence,
        args.min_bend_hz,
        starts,
        targets,
        experiment=experiment,
    )
    stats = comparison.summary
    stats["experiment"] = experiment.name if experiment else args.ft1.name
    stats["min_bend_hz"] = args.min_bend_hz
    named, eligible = stats["named"], stats["eligible_gt"]
    control = stats["control"]
    summary = {
        "experiment": stats["experiment"],
        "control": control,
        "start_c": stats["start_c"],
        "hot_c": stats["hot_c"],
        "h_mhz": s.h_obs,
        "n_mhz": s.n_obs,
        "mode": s.mode,
        "carriers": carriers,
        "profile": result.schedule.kind,
        "method": result.method,
        "flexible": True,
        "pairs": len(s.signal),
        "hot_increment": result.hot_index,
        "confidence": args.confidence,
        "min_bend": args.min_bend_hz,
        "tracks": len(tracks),
        "named": named,
        "listed": stats["listed"],
        "ambiguous": stats["ambiguous"],
        "matched": stats["matched"],
        "eligible": eligible,
        "lists": bool(start),
        "has_target": stats["has_target"],
        "matching": "start_only" if start else None,
        "start_list_sha256": digest(start) if start else None,
        "hot_list_sha256": digest(target) if target else None,
        **settings,
    }
    for key in ("n_mae_hz", "n_pearson_r", "h_mae_hz", "h_pearson_r"):
        summary[key] = stats[key]
    folder.mkdir(exist_ok=True, parents=True)
    write_curves(folder, result, tracks)
    summary.update(
        quicklook.save(
            folder, s, tracks, comparison, lists=summary["lists"], experiment=experiment
        )
    )
    if export:
        summary.update(reconstruct(folder, s, result, tracks, frames))
    summary["guide"] = write_guide(folder)
    panel = scan_panel(result, summary, tracks)
    write_viewer(folder, [panel])
    endpoint = "last" if control else "end of heating at"
    noun = "track" if len(tracks) == 1 else "tracks"
    print(
        f"{result.schedule.kind} profile · {endpoint} increment {result.hot_index}"
        f" · {len(tracks)} {noun} with confidence > {args.confidence:g}"
    )
    if start:
        print(
            f"Named {named} of {stats['listed']} in-window starting peaks"
            f" · {stats['ambiguous']} ambiguous"
        )
    if target:
        print(f"Compared {stats['matched']} of {eligible} eligible reference pairs")
    print(
        f"Results in {folder.resolve()}\n  {summary['guide']}\n  trajectories.csv\n  index.html\n  keypoints.png"
    )
    if start:
        print("  assignments.csv\n  shifts.csv")
    if target:
        print("  shifts.png\n  references.csv")
    if export:
        print(
            "  reconstructed.ft2\n  frames.csv\n"
            f"  keypoints/  {len(summary['snapshots'])} FT2 snapshots, {len(s.signal)} Sparky lists"
        )
    return panel


def main(argv=None):
    defaults = bundled_defaults()
    cli = parser(defaults)
    args = cli.parse_args(argv)
    if defaults and args.standard_fit:
        # Reparse so explicit choices still override the standard settings.
        args = parser().parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
