"""Prepare measured contours, reference endpoints and fitted paths on one grid."""

import csv
import gzip
import io
from collections import defaultdict
from itertools import groupby

import numpy as np
from contourpy import contour_generator

from .evaluation import records
from .references import stable_plane
from .shifts import (
    FITTED,
    MODES,
    REFERENCE,
    SCORE,
    Grid,
    candidates,
    compare,
    scan_tables,
)
from .spectrum import read_ft1


def _paths(folder):
    """Keep the original order of each trajectory, including interpolated gaps."""
    data = defaultdict(dict)
    with gzip.open(folder / "trajectories.csv.gz", "rt") as stream:
        rows = csv.DictReader(stream)
        for (name, track), group in groupby(
            rows, lambda r: (r["experiment"], r["track"])
        ):
            data[name][track] = np.array(
                [(float(r["h_ppm"]), float(r["n_ppm"])) for r in group]
            )
    return data


def export_predictions(data, gb1, eth, out):
    """Export all retained tracks, including unmatched predictions and cooling."""
    kept = {}
    for scene in data:
        view = scene["views"]["filtered"]
        for p in view["predictions"]:
            kept[scene["experiment"], str(p["track"])] = (
                view["summary"]["confidence_threshold"],
                p["assignment"],
            )

    def selected(rows):
        for row in rows:
            pair = kept.get((row["experiment"], row["track"]))
            if pair is None:
                continue
            threshold, label = pair
            yield dict(
                experiment=row["experiment"],
                track=row["track"],
                assignment=label,
                matched=bool(label),
                start_assignment=row["assignment"],
                confidence_threshold=threshold,
                neural_score=row["neural_score"],
                **{k: row[k] for k in peak_fields},
            )

    peak_fields = (
        "h_start",
        "n_start",
        "h_hot",
        "n_hot",
        "h_end",
        "n_end",
        "height_start",
        "height_hot",
        "height_end",
        "height_min",
        "height_max",
        "detection_pass",
        "flags",
    )
    fields = [
        "experiment",
        "track",
        "assignment",
        "matched",
        "start_assignment",
        "confidence_threshold",
        "neural_score",
    ]
    samples = [
        "increment",
        "measured",
        "t1_s",
        "nominal_c",
        "h_ppm",
        "n_ppm",
        "height_noise_units",
    ]
    peaks = list(selected(records(gb1, "peaks") + records(eth, "peaks")))
    with (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=[*fields, *peak_fields], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(peaks)

    index = {(r["experiment"], r["track"]): [r[k] for k in fields] for r in peaks}
    with gzip.GzipFile(out / "trajectories.csv.gz", "wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields + samples)
            for folder in (gb1, eth):
                with gzip.open(folder / "trajectories.csv.gz", "rt") as source:
                    for row in csv.DictReader(source):
                        peak = index.get((row["experiment"], row["track"]))
                        if peak is not None:
                            writer.writerow(peak + [row[k] for k in samples])


def frame(plane, peaks, refs):
    """Use one crop for both match modes, expanding it to include all endpoints."""
    h = [float(p[k]) for p in peaks for k in ("h_start", "h_hot")]
    h.extend(float(r[k]) for r in refs for k in ("ref_h_start", "ref_h"))
    left = max(10.75, np.ceil(4 * (max(h) + 0.1)) / 4)
    right = min(6.75, np.floor(4 * (min(h) - 0.1)) / 4)
    return dict(
        h_left=min(11.5, left),
        h_right=max(5.8, right),
        n_bottom=plane.n[0],
        n_top=plane.n[-1],
    )


def pixels(ppm, bounds):
    """Display column zero is left, row zero is at the bottom, both high ppm."""
    origin = np.array([bounds["h_left"], bounds["n_bottom"]])
    opposite = np.array([bounds["h_right"], bounds["n_top"]])
    return (np.asarray(ppm) - origin) * 255 / (opposite - origin)


def contours(plane, bounds):
    """Contour the native rows and columns before scaling for display."""
    h = plane.h
    keep = (h >= bounds["h_right"]) & (h <= bounds["h_left"])
    x = pixels(np.column_stack((h[keep], np.zeros(keep.sum()))), bounds)[:, 0]
    y = np.linspace(0, 255, len(plane.n))
    generator = contour_generator(x=x, y=y, z=plane.signal[:, keep])
    floor = max(0.55, float(np.quantile(plane.signal, 0.965)))
    levels = floor * 1.85 ** np.arange(6)
    paths = [
        [line.round(3).ravel().tolist() for line in generator.lines(level)]
        for level in levels
    ]
    return levels.tolist(), paths


def _endpoints(row, fields, bounds):
    pair = np.array([float(row[k]) for k in fields]).reshape(2, 2)
    return dict(ppm=pair.ravel().tolist(), xy=pixels(pair, bounds).ravel().tolist())


def keypoints(run, peaks, references, grid, bounds, mode, confidence=SCORE):
    """Use exactly the same one-to-one pairs as the shift scatter plots."""
    summary, matches = compare(run, peaks, references, grid, mode, confidence)
    peaks, refs = candidates(peaks, references, mode, confidence)
    by_name = {m["assignment"]: m["track"] for m in matches}
    by_track = {m["track"]: m["assignment"] for m in matches}
    gt = []
    for r in refs:
        label = r["assignment"]
        gt.append(
            dict(
                assignment=label,
                track=by_name.get(label),
                matched=label in by_name,
                **_endpoints(r, REFERENCE, bounds),
            )
        )
    predictions = []
    for p in peaks:
        track = int(p["track"])
        predictions.append(
            dict(
                assignment=by_track.get(track, ""),
                track=track,
                matched=track in by_track,
                neural_score=float(p["neural_score"]),
                **_endpoints(p, FITTED, bounds),
            )
        )
    return dict(summary=summary, gt=gt, predictions=predictions)


def scenes(gb1, eth, confidence=SCORE):
    """Build the contour background from each scan's own measured signal."""
    tracks = {**_paths(gb1), **_paths(eth)}
    for exp, run, peaks, references in scan_tables(gb1, eth):
        s = read_ft1(exp.path, carriers=exp.carriers)
        plane = stable_plane(
            s,
            remove_delay_first=exp.protein == "PDZ" and s.delay > 0,
            first_point=exp.first_point,
        )
        _, refs = candidates(peaks, references, "start_only")
        bounds = frame(plane, peaks, refs)
        levels, lines = contours(plane, bounds)
        grid = Grid.from_spectrum(s)
        hot = int(run["hot_increment"])
        paths = {}
        for p in peaks:
            path = tracks[exp.name][p["track"]]
            ends = path[[0, hot]].ravel()
            if not np.allclose(ends, [float(p[k]) for k in FITTED], rtol=0, atol=1e-7):
                raise ValueError(
                    f"Check trajectory endpoints in {exp.name}, track {p['track']}"
                )
            paths[p["track"]] = (
                pixels(path[: hot + 1], bounds).round(3).ravel().tolist()
            )
        yield dict(
            experiment=exp.name,
            bounds=bounds,
            levels=levels,
            contours=lines,
            paths=paths,
            views={
                mode: keypoints(run, peaks, references, grid, bounds, mode, confidence)
                for mode in MODES
            },
        )
