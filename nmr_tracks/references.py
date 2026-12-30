"""Eligibility and signed errors for reference lists, plus stable control spectra."""

from dataclasses import dataclass

import numpy as np

from nmr_learning.matching import POSITION_TOLERANCE, pair_within_gate


def reference_pairs(spectrum, starts, targets):
    """Keep the original list order, including incomplete and excluded labels."""
    for name in dict.fromkeys([*starts, *targets]):
        start = starts.get(name)
        target = targets.get(name)
        row = dict(assignment=name, track=None)
        if start is not None:
            row.update(ref_h_start=start[0], ref_n_start=start[1])
        if target is not None:
            row.update(ref_h=target[0], ref_n=target[1])
        if start is None:
            row["status"] = "missing_start"
        elif target is None:
            row["status"] = "missing_target"
        elif not all(spectrum.contains(point) for point in (start, target)):
            row["status"] = "outside_window"
        else:
            row["status"] = "unmatched"
        yield row


def within_tolerance(error):
    h, n = POSITION_TOLERANCE
    return bool(abs(error[0]) <= h and abs(error[1]) <= n)


def position_errors(initial, estimate, start, target):
    """Signed errors are predicted minus annotated, in native ppm."""
    initial_error = initial - start
    error = estimate - target
    change_error = error - initial_error
    return dict(
        status="within" if within_tolerance(error) else "outside_tolerance",
        predicted_h=estimate[0],
        predicted_n=estimate[1],
        err_start_h=initial_error[0],
        err_start_n=initial_error[1],
        err_h=error[0],
        err_n=error[1],
        err_change_h=change_error[0],
        err_change_n=change_error[1],
    )


@dataclass(frozen=True)
class StablePlane:
    """Conventional stable FT in units of the positive contour threshold."""

    h: np.ndarray
    n: np.ndarray
    signal: np.ndarray

    def maxima(self):
        from scipy.ndimage import maximum_filter

        maxima = self.signal == maximum_filter(self.signal, size=(7, 3))
        row, col = np.where(maxima & (self.signal >= 1))
        return np.column_stack((self.h[col], self.n[row]))


def stable_plane(spectrum, *, remove_delay_first=False, first_point=0.5):
    """Independent control spectra for checking the fitted endpoints."""
    pairs = len(spectrum.signal)
    window = np.cos(np.linspace(0, np.pi / 2, pairs))
    if not remove_delay_first:
        window[0] *= first_point
    noise = spectrum.noise * np.linalg.norm(window)
    signal = (
        spectrum.conventional(
            remove_delay_first=remove_delay_first, first_point=first_point
        )
        / noise
    )
    threshold = max(8, 0.05 * signal.max())
    h = spectrum.proton(np.arange(signal.shape[1]))
    n = spectrum.nitrogen((0.5 - np.arange(len(signal)) / len(signal)) * pairs)
    return StablePlane(h, n, signal / threshold)


def endpoint_support(endpoints, maxima):
    """Test for a nearby local maximum, without reusing one for two tracks."""
    supported = np.zeros(len(endpoints), dtype=bool)
    rows, _, _ = pair_within_gate(endpoints, maxima, [0.030, 0.20])
    supported[rows] = True
    return supported
