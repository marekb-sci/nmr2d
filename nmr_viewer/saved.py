"""Adapt saved trajectories and optional Sparky overlays to the offline viewer."""

import argparse
from pathlib import Path

import numpy as np

from nmr_tracks.artifacts import locations, output_directory, read_scan
from nmr_tracks.experiments import Experiment, stable_paths
from nmr_tracks.pairing import match_list, read_list

from .viewer import encode_magnitude, write_viewer


def overlays(scan, args):
    """Use actual increment indices, even for a cooling leg after the hot point."""
    m = scan.meta
    hot = m["hot_increment"]
    sources = {}
    if args.catalog_lists:
        if not m["protein"]:
            raise ValueError("--catalog-lists requires predictions from a catalog")
        exp = Experiment.from_metadata(m)
        g = np.asarray(m["fraction"][: hot + 1])
        for temp, path in stable_paths(exp).items():
            if temp == exp.start:
                sources[0] = path
            if temp == exp.hot:
                sources[hot] = path
            elif temp != exp.start:
                fraction = (temp - exp.start) / (exp.hot - exp.start)
                sources[int(np.argmin(abs(g - fraction)))] = path
    if args.start_list:
        sources[0] = args.start_list
    if args.hot_list:
        sources[hot] = args.hot_list
    for value, path in args.list_at:
        j = int(value)
        if not 0 <= j < m["pairs"] or j in sources:
            raise ValueError(
                f"Expected a distinct in-range increment for --list-at {value}"
            )
        sources[j] = Path(path)
    points = {}
    if m["stage"] == "paired":
        points[0] = {
            r["assignment"]: (float(r["h_ppm"]), float(r["n_ppm"]))
            for r in scan.annotations
        }
    for j, path in sources.items():
        new = read_list(path)
        if j == 0 and 0 in points and points[0] != new:
            raise ValueError(
                "The supplied starting list conflicts with the paired assignments"
            )
        points[j] = new
    return dict(sorted(points.items()))


def display_tracks(scan, points):
    """Never reassign paired predictions. Raw labels are local to the display."""
    tracks = [p.copy() for p in scan.tracks]
    if scan.meta["stage"] == "raw" and points:
        first = min(points)
        for label, match in match_list(scan, points[first], first).items():
            tracks[match.index]["assignment"] = label
    ambiguous = {r["assignment"] for r in scan.annotations if r["ambiguous"] == "True"}
    hot = scan.meta["hot_increment"]
    for track in tracks:
        h, n, label = track["h"], track["n"], track["assignment"]
        if label in ambiguous:
            track["flags"] = (track["flags"] + "|ambiguous_assignment").lstrip("|")
        track.update(
            h_start=h[0],
            n_start=n[0],
            h_hot=h[hot],
            n_hot=n[hot],
            delta_h=h[hot] - h[0],
            delta_n=n[hot] - n[0],
            refs=[[j, *p[label]] for j, p in points.items() if label in p],
        )
    return tracks


def saved_panel(folder, args):
    scan = read_scan(folder)
    m = scan.meta
    points = overlays(scan, args)
    tracks = display_tracks(scan, points)
    keys = (
        "experiment",
        "protein",
        "method",
        "control",
        "start_c",
        "hot_c",
        "profile",
        "pairs",
        "mode",
        "hot_increment",
        "confidence",
        "carriers",
        "h_mhz",
        "n_mhz",
        "stage",
        "trajectory",
        "amplitude",
    )
    meta = {key: m[key] for key in keys}
    for key in (
        "position_points",
        "departure_ppm",
        "line_correction",
        "adaptive_departure",
        "score_threshold",
        "residual_threshold",
    ):
        if key in m:
            meta[key] = m[key]
    meta.update(
        flexible=m["trajectory"] == "curved",
        min_bend=m["min_bend_hz"],
        lists=bool(points),
        anchor=min(points, default=None),
        named=sum(bool(p["assignment"]) for p in tracks),
        listed=sum(a["status"] != "outside_window" for a in scan.annotations),
        tracks=len(tracks),
    )
    pixels = ""
    if (folder / "magnitude.npy").is_file():
        values = np.load(folder / "magnitude.npy", allow_pickle=False)
        if values.shape != (m["pairs"], m["width"]) or not np.isfinite(values).all():
            raise ValueError(f"Invalid measured magnitude in {folder}")
        pixels = encode_magnitude(values)
    return dict(
        meta=meta,
        tracks=tracks,
        g=m["fraction"],
        t1=[t * 1000 for t in m["t1_s"]],
        measured=m["measured"],
        left=m["h_left"],
        step=m["h_step"],
        width=m["width"],
        pixels=pixels,
        overlays=[
            dict(
                increment=j,
                points=[
                    [label, h, n]
                    for label, (h, n) in data.items()
                    if scan.contains((h, n))
                ],
            )
            for j, data in points.items()
        ],
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "input", type=Path, help="raw or paired predictions for a single scan or batch"
    )
    cli.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for the standalone viewer",
    )
    cli.add_argument("--start-list", type=Path, help="overlay a starting list")
    cli.add_argument(
        "--hot-list", type=Path, help="overlay a list at the end of heating"
    )
    cli.add_argument(
        "--list-at",
        action="append",
        nargs=2,
        default=[],
        metavar=("INDEX", "LIST"),
        help="overlay a list at a specific increment (repeatable)",
    )
    cli.add_argument(
        "--catalog-lists", action="store_true", help="overlay available catalog lists"
    )
    args = cli.parse_args(argv)
    try:
        paths = locations(args.input)
        if len(paths) > 1 and (args.start_list or args.hot_list or args.list_at):
            raise ValueError(
                "Use one scan for explicit lists or --catalog-lists for a batch"
            )
        panels = [saved_panel(args.input / path, args) for path in paths]
        output_directory(args.out, args.input)
        write_viewer(args.out, panels)
        print(f"Open {args.out / 'index.html'}")
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
