"""Prepare measured contours, reference endpoints and fitted paths on one grid."""

import numpy as np
from contourpy import contour_generator

from nmr_viewer.shifts import (
    FITTED,
    REFERENCE,
    SCORE,
    candidates,
)


def frame(plane, peaks, refs):
    """Use one crop for both match modes, expanding it to include all endpoints."""
    h = [float(p[k]) for p in peaks for k in ("h_start", "h_hot")]
    h.extend(float(r[k]) for r in refs for k in ("ref_h_start", "ref_h"))
    left = max(10.75, np.ceil(4 * (max(h, default=plane.h[0]) + 0.1)) / 4)
    right = min(6.75, np.floor(4 * (min(h, default=plane.h[-1]) - 0.1)) / 4)
    return dict(
        h_left=min(plane.h[0], left),
        h_right=max(plane.h[-1], right),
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


def keypoints(summary, matches, peaks, references, bounds):
    """Use exactly the same one-to-one pairs as the shift scatter plots."""
    threshold = summary["confidence_threshold"]
    confidence = SCORE if threshold is None else threshold
    peaks, refs = candidates(peaks, references, summary["mode"], confidence)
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
                neural_score=p["neural_score"],
                **_endpoints(p, FITTED, bounds),
            )
        )
    return dict(summary=summary, gt=gt, predictions=predictions)
