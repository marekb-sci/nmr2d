"""One-to-one endpoint evaluation on independent synthetic spectra."""

from dataclasses import dataclass

import numpy as np

from .matching import POSITION_TOLERANCE, match_starts


@dataclass
class Example:
    truth: np.ndarray
    detected: np.ndarray
    profile: str
    increments: int
    n_step: float
    h_step: float = 0.00782


def match(example, threshold):
    """Freeze proposals by their starts, then test both ends on those pairs."""
    truth = example.truth[:, :4]
    candidates = example.detected
    points = candidates[candidates[:, 5] >= threshold, :4]
    ppm = np.array([example.h_step, example.n_step] * 2)
    row, col, _ = match_starts(truth[:, :2] * ppm[:2], points[:, :2] * ppm[:2])
    error = (truth[row] - points[col]) * ppm
    keep = np.all(abs(error.reshape(-1, 2, 2)) <= POSITION_TOLERANCE, axis=(1, 2))
    return len(truth), len(points), error[keep]


def score(examples, threshold):
    truth = detected = 0
    errors = []
    for sample in examples:
        count, proposals, hits = match(sample, threshold)
        truth += count
        detected += proposals
        errors.append(hits)
    errors = np.concatenate(errors) if errors else np.empty((0, 4))
    hits = len(errors)
    result = {
        "matching": "start_only",
        "spectra": len(examples),
        "true": truth,
        "predicted": detected,
        "hits": hits,
        "precision": hits / max(detected, 1),
        "recall": hits / max(truth, 1),
        "f1": 2 * hits / max(truth + detected, 1),
        "threshold": threshold,
    }
    if hits:
        changes = errors[:, 2:] - errors[:, :2]
        result["hit_median_abs_endpoint_ppm"] = np.median(abs(errors), axis=0).tolist()
        result["hit_median_abs_displacement_ppm"] = np.median(
            abs(changes), axis=0
        ).tolist()
    return result


def choose_threshold(examples):
    grid = (0.12, 0.17, 0.22, 0.27, 0.32, 0.37, 0.42, 0.47, 0.52, 0.57, 0.62, 0.67)
    return max((score(examples, t) for t in grid), key=lambda s: s["f1"])
