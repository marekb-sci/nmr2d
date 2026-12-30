"""One-to-one position matching shared by Colab validation and FT1 analysis."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

# Both axes are in (1H, 15N) ppm. Naming and scoring have different tolerances.
START_SCALES = (0.035, 0.25)
POSITION_TOLERANCE = (0.020, 0.150)


def pair_within_gate(left, right, scales):
    """Maximize the number inside the unit ellipse, then minimize total distance."""
    cost = cdist(left / scales, right / scales)
    # A dummy column for each row allows incomplete lists in either direction.
    penalty = len(left) + 1
    padded = np.full((len(left), len(right) + len(left)), float(penalty))
    padded[:, : len(right)] = np.where(cost <= 1, cost, 2 * penalty)
    rows, cols = linear_sum_assignment(padded)
    keep = cols < len(right)
    return rows[keep], cols[keep], cost


def match_starts(reference, fitted):
    """Assign from two arrays of initial (1H, 15N) positions in ppm."""
    return pair_within_gate(reference, fitted, START_SCALES)
