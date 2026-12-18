"""Plot endpoint maps and displacement errors from paired scans and their scores."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from nmr_tracks import read_ft1
from nmr_tracks.artifacts import (
    digest,
    locations,
    output_directory,
    read_csv,
    read_scan,
)
from nmr_tracks.experiments import Experiment
from nmr_tracks.references import stable_plane

from . import keypoint_plots, shift_plots
from .keypoints import contours, frame, keypoints, pixels
from .saved import display_tracks
from .shifts import MODES, SCORE, Grid, candidates, compare, confidence_option


def endpoint_rows(paired, evaluation):
    """Check that the evaluation belongs to the displayed trajectories."""
    summaries = {}
    references = defaultdict(list)
    for row in read_csv(evaluation / "summary.csv"):
        if row["target"] in ("endpoint", "control"):
            name = row["experiment"]
            if name in summaries:
                raise ValueError(f"Multiple endpoints for {name}")
            summaries[name] = row
    for row in read_csv(evaluation / "comparisons.csv"):
        if row["target"] in ("endpoint", "control"):
            references[row["experiment"]].append(row)

    for path in locations(paired):
        scan = read_scan(paired / path, "paired")
        m = scan.meta
        name = m["experiment"]
        if not Path(name).parts or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid experiment name {name}")
        row = summaries.get(name)
        if not row or row["increment"] != str(m["hot_increment"]):
            raise ValueError(f"Missing hot endpoint for {name}")
        fields = ("trajectory", "amplitude", "method", "tracks", "pairs", "named")
        if row["start_sha256"] != m["start_list_sha256"] or any(
            row[k] != str(m[k]) for k in fields
        ):
            raise ValueError(f"Evaluation settings do not match {name}")
        peaks = display_tracks(scan, {})
        named = {p["assignment"]: p for p in peaks if p["assignment"]}
        refs = references[name]
        for ref in refs:
            peak = named.get(ref["assignment"])
            track = str(peak["track"]) if peak else ""
            if ref["track"] != track or ref["increment"] != row["increment"]:
                raise ValueError(f"Conflicting track assignment in {name}")
            if ref["status"] in ("within", "outside_tolerance"):
                if not peak or any(
                    float(ref["predicted_" + axis]) != peak[axis + "_hot"]
                    for axis in ("h", "n")
                ):
                    raise ValueError(f"Different fitted endpoint in {name}")
        _, eligible = candidates(peaks, refs, "start_only")
        if len(eligible) != int(row["eligible"]):
            raise ValueError(f"Incomplete comparisons for {name}")
        yield scan, peaks, refs


def measured_plane(meta):
    """The contour background needs the original complex data and phase mode."""
    source = Path(meta["source"])
    if digest(source) != meta["source_sha256"]:
        raise ValueError(f"Changed FT1 at {source}")
    pad = 0.1 * meta["h_step"]
    band = meta["h_right"] - pad, meta["h_left"] + pad
    s = read_ft1(source, meta["mode"], band, carriers=meta["carriers"])
    exp = Experiment.from_metadata(meta)
    plane = stable_plane(
        s,
        remove_delay_first=exp.protein == "PDZ" and s.delay > 0,
        first_point=exp.first_point,
    )
    return plane, Grid.from_spectrum(s)


def make_scene(scan, peaks, refs, confidence=SCORE):
    m = scan.meta
    plane, grid = measured_plane(m)
    _, eligible = candidates(peaks, refs, "start_only")
    bounds = frame(plane, peaks, eligible)
    levels, lines = contours(plane, bounds)
    stop = m["hot_increment"] + 1
    paths = {}
    for peak in peaks:
        coords = np.column_stack((peak["h"][:stop], peak["n"][:stop]))
        paths[peak["track"]] = pixels(coords, bounds).round(3).ravel().tolist()

    views, shifts = {}, []
    for mode in MODES:
        summary, matches = compare(m, peaks, refs, grid, mode, confidence)
        shifts.append((summary, matches, grid))
        views[mode] = keypoints(summary.copy(), matches, peaks, refs, bounds)
    scene = dict(
        experiment=m["experiment"],
        bounds=bounds,
        levels=levels,
        contours=lines,
        paths=paths,
        views=views,
    )
    return scene, shifts


def render(paired, evaluation, out, confidence=SCORE):
    scenes, comparisons = [], []
    for scan, peaks, refs in endpoint_rows(paired, evaluation):
        scene, shifts = make_scene(scan, peaks, refs, confidence)
        scenes.append(scene)
        comparisons.extend(shifts)
    output_directory(out, paired)
    keypoint_plots.render(scenes, out / "maps")
    keypoint_plots.gallery(scenes, out / "maps")
    shift_plots.render(comparisons, out / "shifts")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paired", type=Path, help="paired predictions for a scan or batch")
    cli.add_argument("evaluation", type=Path, help="corresponding endpoint scores")
    cli.add_argument("--out", type=Path, required=True, help="new gallery directory")
    confidence_option(cli)
    args = cli.parse_args(argv)
    try:
        render(args.paired, args.evaluation, args.out, args.confidence)
    except (OSError, ValueError) as error:
        cli.error(str(error))
    print(f"Open maps/index.html and shifts/index.html under {args.out}")


if __name__ == "__main__":
    main()
