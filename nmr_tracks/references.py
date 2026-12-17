"""Optional after-fit naming and validation against independent stable lists."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .validation import pair_within_gate


def read_list(path):
    """Read SPARKY Assignment/w1/w2, returning (1H, 15N) ppm by label."""
    result = {}
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        fields = line.split()
        if not fields or fields[0] == "Assignment":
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
    row, col, distances = pair_within_gate(points, endpoints[:, :2], [0.035, 0.25])
    matches = {}
    for i, j in zip(row, col):
        d = distances[i, j]
        close = min(1.0, d + 0.25)
        ambiguous = (distances[i] <= close).sum() > 1 or (
            distances[:, j] <= close
        ).sum() > 1
        matches[labels[i]] = Match(int(j), float(d), bool(ambiguous))
    return matches


def in_window(point, spectrum):
    h, n = point
    rows, cols = spectrum.signal.shape
    return (
        spectrum.proton(cols - 1) <= h <= spectrum.h_left
        and abs(n - spectrum.n_carrier) < rows * spectrum.n_step / 2
    )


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
        elif not all(in_window(point, spectrum) for point in (start, target)):
            row["status"] = "outside_window"
        else:
            row["status"] = "unmatched"
        yield row


def compare(result, starts, targets, matches, fraction):
    """Yield every reference outcome, including missing and out-of-window labels."""
    endpoints = result.endpoints()
    predictions = result.at_fraction(fraction)
    for row in reference_pairs(result.spectrum, starts, targets):
        name = row["assignment"]
        match = matches.get(name)
        row["track"] = match.index + 1 if match else None
        if match is not None and row["status"] == "unmatched":
            p = endpoints[match.index]
            estimate = predictions[match.index]
            initial_error = p[:2] - starts[name]
            error = estimate - targets[name]
            change_error = error - initial_error
            hit = abs(error[0]) <= 0.020 and abs(error[1]) <= 0.150
            row.update(
                status="within" if hit else "outside_tolerance",
                predicted_h=estimate[0],
                predicted_n=estimate[1],
                err_start_h=initial_error[0],
                err_start_n=initial_error[1],
                err_h=error[0],
                err_n=error[1],
                err_change_h=change_error[0],
                err_change_n=change_error[1],
                ambiguous=match.ambiguous,
            )
        yield row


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
