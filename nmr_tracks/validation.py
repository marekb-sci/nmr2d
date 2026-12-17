"""Signal-level cross-validation independent of all peak lists."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .estimator import estimate
from .spectrum import Calibration


def pair_within_gate(left, right, scales):
    """Match as many points as possible within a scaled Euclidean distance of 1."""
    cost = cdist(left / scales, right / scales)
    # A dummy column for each row allows incomplete lists in either direction.
    penalty = len(left) + 1
    padded = np.full((len(left), len(right) + len(left)), float(penalty))
    padded[:, : len(right)] = np.where(cost <= 1, cost, 2 * penalty)
    rows, cols = linear_sum_assignment(padded)
    keep = cols < len(right)
    return rows[keep], cols[keep], cost


@dataclass
class Validation:
    folds: int
    moving_score: float
    stationary_score: float
    h_only_score: float
    recovery: np.ndarray
    deviations: np.ndarray
    trajectory_rms: np.ndarray
    fraction_rms: np.ndarray
    height_rms: np.ndarray


def _splits(n, folds):
    if not 2 <= folds <= n // 2 or n - int(np.ceil(n / folds)) < 8:
        raise ValueError("Too few increments for the requested number of folds")
    # Randomly leave out one quadrature pair per short block to avoid
    # periodic gaps that would alias peaks along the indirect dimension.
    rng = np.random.default_rng(42)
    groups = np.concatenate([rng.permutation(folds) for _ in range(0, n, folds)])
    for k in range(folds):
        yield groups[:n] == k


def _predict(spectrum, mask, kind, options):
    training = spectrum.signal.copy()
    training[mask] = 0
    partial = estimate(replace(spectrum, signal=training), kind, **options)
    # Compare in the original coordinates and units. Only training data
    # contributed to the phase correction, line shapes and peak detection.
    correction = partial.calibration
    inverse = Calibration(1 / correction.ratio, -correction.phase)
    return inverse.apply(partial.prediction[mask]), partial


def masked_fits(spectrum, result, folds, **options):
    """Yield hidden indices, original-frame predictions and independent refits."""
    options = {**result.fit_options, **options}
    kind = result.schedule.kind
    if kind == "provided":
        options["fraction"] = result.schedule.fraction
    # A missing acquisition row cannot serve as a zero-valued test target.
    observed = np.flatnonzero(np.any(spectrum.signal, axis=1))
    for selected in _splits(len(observed), folds):
        mask = observed[selected]
        prediction, partial = _predict(spectrum, mask, kind, options)
        yield mask, prediction, partial


def validate_signal(spectrum, result, folds=5, **options):
    """Hide whole t1 pairs and reuse the fit settings unless overridden."""
    options = {**result.fit_options, **options}
    reference = result.endpoints()
    path = result.coordinates()
    heights = result.heights()
    height_error = np.zeros_like(heights)
    path_error = np.zeros_like(path)
    fraction_error = np.zeros_like(result.schedule.fraction)
    kind = result.schedule.kind
    if kind == "provided":
        options["fraction"] = result.schedule.fraction
    errors = np.full((folds, len(reference), 4), np.nan)
    static_error = moving_error = h_only_error = 0
    # Restricted comparators use the analytical detector. The CNN was
    # trained for two independent motion components.
    baseline = {
        k: v
        for k, v in options.items()
        if k not in ("weights", "trajectory_weights", "neural_only", "score_threshold")
    }
    fits = masked_fits(spectrum, result, folds, **options)
    for fold, (mask, moving, partial) in enumerate(fits):
        target = spectrum.signal[mask]
        points = partial.endpoints()
        h_only, _ = _predict(spectrum, mask, kind, dict(baseline, fixed_n=True))
        h_only_error += np.sum(abs(h_only - target) ** 2)
        static_options = {k: v for k, v in baseline.items() if k != "fraction"}
        static, _ = _predict(spectrum, mask, "stationary", static_options)
        moving_error += np.sum(abs(moving - target) ** 2)
        static_error += np.sum(abs(static - target) ** 2)
        row, col, _ = pair_within_gate(reference, points, [0.035, 0.25, 0.035, 0.25])
        errors[fold, row] = points[col] - reference[row]
        # Include changes in the inferred heating curve in the path deviations.
        path_error[row] += (partial.coordinates()[col] - path[row]) ** 2
        height_error[row] += (partial.heights()[col] - heights[row]) ** 2
        fraction_error += (partial.schedule.fraction - result.schedule.fraction) ** 2
    total = np.sum(abs(spectrum.signal) ** 2)
    recovery = np.isfinite(errors[:, :, 0]).mean(axis=0)
    # Evaluate changes within the same refit so that shared endpoint errors cancel.
    change = errors[:, :, 2:] - errors[:, :, :2]
    errors = np.concatenate((errors, change), axis=2)
    counts = np.where(recovery > 0, folds * recovery, np.nan)
    deviations = np.sqrt(np.nansum(errors**2, axis=0) / counts[:, None])
    return Validation(
        folds,
        1 - moving_error / total,
        1 - static_error / total,
        1 - h_only_error / total,
        recovery,
        deviations,
        np.sqrt(path_error / counts[:, None, None]),
        np.sqrt(fraction_error / folds),
        np.sqrt(height_error / counts[:, None]),
    )
