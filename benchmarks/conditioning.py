"""Condition a simulated population on one independent, stable starting state."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from nmr_learning.acquisition import draw, protocol
from nmr_learning.processing import window
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest
from nmr_tracks.experiments import GB1_CARRIERS, is_calibrated_gb1
from nmr_tracks.pairing import read_list


def _reference_peaks(path, protein, points, info):
    """Estimate relative heights and find bright maxima missing from the list."""
    if path.is_dir():
        path = path / "test.ft1"
    carriers = None
    if protein == "GB1" and is_calibrated_gb1(path):
        carriers = GB1_CARRIERS
    s = read_ft1(path, "auto", carriers=carriers)
    n = len(s.signal)
    if n not in (64, 128) or not all(s.contains(point) for point in points):
        raise ValueError("Check the stable FT1 grid and the reference-list coordinates")
    info.update(ft1_sha256=digest(path), ft1_mode=s.mode, ft1_pairs=n)

    # Pad the indirect transform eightfold. Use a small neighborhood to
    # accommodate rounding in the list and the finite direct grid.
    plane = s.conventional(size=8 * n) / s.noise
    y = 8 * (n / 2 - (points[:, 1] - s.n_carrier) / s.n_step)
    x = (s.h_left - points[:, 0]) / s.h_step
    row = y.round().astype(int).clip(0, len(plane) - 1)
    heights = maximum_filter(plane, size=(5, 3))[row, x.round().astype(int)]
    median = np.median(heights)
    threshold = 6 * np.linalg.norm(window(n))
    if median < threshold:
        raise ValueError(
            "Too little signal at the reference peaks. Check the stable FT1"
        )

    # Suppress shoulders within a native indirect bin and three H pixels.
    local = maximum_filter(plane, size=(17, 7))
    i, j = np.where((plane == local) & (plane > max(0.25 * median, threshold)))
    extra = np.column_stack((s.proton(j), s.nitrogen(n / 2 - i / 8)))
    unit = np.array([3 * s.h_step, s.n_step])
    distance = cdist(extra / unit, points / unit).min(axis=1)
    keep = distance > 1.5
    return heights / median, extra[keep], plane[i[keep], j[keep]] / median


def _rank(x):
    return (rankdata(x) - 0.5) / len(x)


def _include_unlisted(cold, named, indices, points, measured, expected):
    """Match extra maxima to remaining paths using location and log strength."""
    heights, extra, strength = measured
    free = np.flatnonzero(~named)
    spread = np.array(cold.protocol.group.spread)
    centers = cold.path[:, 0]
    cost = cdist(extra / spread, centers[free] / spread, "sqeuclidean")
    cost += 2 * np.log(strength[:, None] / expected[free]) ** 2
    rows, cols = linear_sum_assignment(cost)
    matched = np.r_[indices, free[cols]]
    observed = np.r_[heights, strength[rows]]
    return matched, np.vstack((points, extra[rows])), observed


def _blend_heights(height, indices, observed, expected):
    """Shrink the ratio toward one and preserve total squared center height."""
    # A local maximum can blend several lines. Limit the relative correction
    # to a factor of two before the common rescaling.
    ratio = (observed / expected[indices]).clip(0.25, 4)
    adjusted = height.copy()
    adjusted[indices] *= np.sqrt(ratio)[:, None]
    adjusted *= np.linalg.norm(height) / np.linalg.norm(adjusted)
    return adjusted


def anchor(pop, seed, reference_list, reference_ft1=None):
    """Use only the starting list and, optionally, a stable spectrum."""
    p = pop.protocol
    entries = read_list(reference_list, include_height=True)
    labels, excluded = [], []
    for label, (h, n, _) in sorted(entries.items()):
        in_band = 5.8 <= h <= 11.5 and abs(n - p.n_carrier) < p.n_sw / (2 * p.n_mhz)
        if in_band:
            labels.append(label)
        else:
            excluded.append(label)
    capacity = int(pop.named.sum())
    if not 1 <= len(labels) <= capacity:
        raise ValueError(f"Expected 1 to {capacity} assigned in-band reference peaks")
    info = dict(
        sha256=digest(reference_list),
        temperature_c=p.start_c,
        outside_window=excluded,
    )
    points = np.array([entries[label][:2] for label in labels])
    heights = [entries[label][2] for label in labels]
    pairs = 128 if p.protein == "PDZ" else 64
    measured = None
    if reference_ft1 is not None:
        measured = _reference_peaks(Path(reference_ft1), p.protein, points, info)
        heights = measured[0]
        pairs = info["ft1_pairs"]

    # The first measured pair can already be warm. Replay a stable control
    # with the same latent population to find the nominal start coordinates.
    stable = protocol(
        p.protein, "control", pairs, start_c=p.start_c, calibration=p.calibration
    )
    cold = draw(stable, np.random.default_rng(seed))
    expected = cold.height.mean(1)
    if measured is not None:
        expected = cold.height @ window(pairs)
        expected /= np.median(expected[cold.named])

    start = cold.path[cold.named, 0]
    spread = np.array(p.group.spread)
    cost = cdist(points / spread, start / spread, "sqeuclidean")
    use_rank = len(set(heights)) > 1 and all(v is not None and v > 0 for v in heights)
    if use_rank:
        # A uniform fractional rank has variance 1/12.
        cost += 12 * (_rank(heights)[:, None] - _rank(expected[cold.named])) ** 2
    info["used_height_ranks"] = use_rank
    # Every reference row is matched because the capacity was checked above.
    _, indices = linear_sum_assignment(cost)
    named = np.zeros_like(pop.named)
    named[indices] = True
    names = {int(i): label for i, label in zip(indices, labels, strict=True)}
    height = pop.height
    if measured is not None:
        indices, points, observed = _include_unlisted(
            cold, named, indices, points, measured, expected
        )
        info["unlisted_maxima"] = len(measured[1])
        info["unlisted_matched"] = len(indices) - len(labels)
        height = _blend_heights(height, indices, observed, expected)
    path = pop.path.copy()
    path[indices] += (points - cold.path[indices, 0])[:, None]
    return replace(pop, path=path, named=named, height=height), names, info
