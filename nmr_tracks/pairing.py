"""One-to-one naming from one annotated list, without using future positions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nmr_learning.matching import match_starts
from nmr_learning.matching import pair_within_gate as pair_within_gate

from .artifacts import Scan, digest


def read_list(path, *, include_height=False):
    """Return (1H, 15N) ppm by label, optionally appending a SPARKY Data Height."""
    result = {}
    has_height = False
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "Assignment":
            has_height = fields[3:5] == ["Data", "Height"]
            continue
        if fields[0].isdigit() and len(fields) >= 4 and "-" in fields[1]:
            fields = fields[1:]  # indexed export
        if fields[0] == "?-?":
            continue
        try:
            label, n, h = fields[:3]
            point = (float(h), float(n))
            if not np.all(np.isfinite(point)) or label in result:
                raise ValueError
            if include_height:
                height = float(fields[3]) if has_height and len(fields) > 3 else None
                if height is not None and not np.isfinite(height):
                    raise ValueError
                point = (*point, height)
        except ValueError as exc:
            raise ValueError(
                f"{path} line {number} has invalid or duplicate peak data"
            ) from exc
        result[label] = point
    return result


@dataclass(frozen=True)
class Match:
    index: int
    distance: float
    ambiguous: bool


def assign(endpoints, starts):
    """Identify peaks by their fitted *starting* positions only."""
    if not starts or not len(endpoints):
        return {}
    labels = list(starts)
    points = np.array(list(starts.values()))
    row, col, distances = match_starts(points, endpoints[:, :2])
    matches = {}
    for i, j in zip(row, col):
        d = distances[i, j]
        close = min(1.0, d + 0.25)
        ambiguous = (distances[i] <= close).sum() > 1 or (
            distances[:, j] <= close
        ).sum() > 1
        matches[labels[i]] = Match(int(j), float(d), bool(ambiguous))
    return matches


def match_list(scan, points, increment):
    """Use only the positions at one increment. Also used for display-only labels."""
    visible = {name: point for name, point in points.items() if scan.contains(point)}
    return assign(scan.positions(increment), visible)


def name_tracks(window, tracks, starts):
    """Freeze names at increment zero, retaining missed names and unnamed tracks."""
    tracks = [dict(p, assignment="") for p in tracks]
    fitted = np.array([(p["h"][0], p["n"][0]) for p in tracks]).reshape(-1, 2)
    visible = {name: point for name, point in starts.items() if window.contains(point)}
    matches = assign(fitted, visible)
    annotations = []
    for name, (h, n) in starts.items():
        match = matches.get(name)
        row = dict(
            assignment=name,
            h_ppm=h,
            n_ppm=n,
            status="unmatched" if name in visible else "outside_window",
            track=None,
            distance=None,
            ambiguous=None,
        )
        if match:
            track = tracks[match.index]
            track["assignment"] = name
            row.update(
                status="paired",
                track=track["track"],
                distance=match.distance,
                ambiguous=match.ambiguous,
            )
        annotations.append(row)
    return tracks, annotations


def pair(scan, start_list):
    """Attach the starting list to a raw scan without changing its fit."""
    if scan.meta["stage"] != "raw":
        raise ValueError("Pairing requires raw predictions")
    tracks, annotations = name_tracks(scan, scan.tracks, read_list(start_list))
    meta = dict(
        scan.meta,
        stage="paired",
        matching="start_only",
        named=sum(bool(p["assignment"]) for p in tracks),
        start_list_sha256=digest(start_list),
        start_list=start_list.name,
    )
    return Scan(meta, tracks, annotations)
