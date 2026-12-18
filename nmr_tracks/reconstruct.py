"""Write fitted NMRPipe planes and Sparky positions in acquisition order."""

import csv
import re
from dataclasses import replace

import numpy as np

from .fit import Model, line_shape
from .spectrum import Calibration


def _text(header, start, words, text):
    field = header[start : start + words].view("u1")
    field[:] = 0
    data = text.encode("ascii")[: len(field) - 1]
    field[: len(data)] = np.frombuffer(data, dtype="u1")


def _header(s, data, title, snapshot):
    """NMRPipe real 2D, F2 (¹H) across columns and F1 (¹⁵N) down rows."""
    source = s.pipe_header
    pairs = len(s.signal)
    rows, cols = data.shape
    head = np.zeros(512, dtype="<f4")
    head[1:3] = 0xEEEEEEEE, 2.345  # IEEE floats and NMRPipe byte-order sentinel
    head[9] = 2
    head[24:28] = 2, 1, 3, 4
    head[[15, 32, 51, 54, 55, 56, 106, 220, 222, 399, 442]] = 1
    head[99], head[219], head[443] = cols, rows, rows
    head[256] = 2  # complex indirect acquisition, now transformed to real
    _text(head, 16, 2, "1H")
    _text(head, 18, 2, "15N")
    _text(head, 297, 15, title)

    # Keep the calibrated direct axis, including any extraction in the input.
    direct = [66, 79, 95, 96, 97, 100, 101, 108, 109, 110, 119, 257, 258, 386, 413]
    head[direct] = source[direct]
    head[415:419] = source[415:419]
    if not head[79]:
        head[79] = cols // 2 + 1
        head[66] = (head[101] + head[100] * (1 - head[79] / cols)) / s.h_obs
    if not head[96]:
        head[96], head[97], head[108] = cols, cols, -cols

    # ORIG is the last frequency in Hz. CENTER is one-based.
    head[67], head[80], head[98] = s.n_carrier, rows // 2 + 1, rows
    head[218], head[229] = s.n_obs, s.n_sw
    head[249] = s.n_carrier * s.n_obs - s.n_sw * (0.5 - 1 / rows)
    head[387], head[428], head[437] = pairs, pairs, -rows
    head[414] = 1
    head[420:424] = 0.5, 1, 1, -0.5  # cosine window with half first point
    if not snapshot:
        if s.mode == "states":
            head[245:247] = 90, 180
        elif s.mode == "echo":
            head[245] = 90
    head[250] = 1
    head[[247, 251]] = data.max()
    head[[248, 252]] = data.min()
    return head


def write_ft2(path, spectrum, plane, title, *, snapshot=False):
    """Place a real, fitted amide window back into the original proton grid."""
    s = spectrum
    if s.pipe_header is None:
        raise ValueError("FT2 export requires an NMRPipe acquisition header")
    rows, width = plane.shape
    if width != s.signal.shape[1] or rows < len(s.signal) or rows % 2:
        raise ValueError("Unexpected FT2 plane dimensions")
    full = np.zeros((rows, int(s.pipe_header[99])), dtype="<f4")
    full[:, s.h_offset : s.h_offset + width] = plane
    if not np.isfinite(full).all():
        raise ValueError("Non-finite intensity in the reconstructed spectrum")
    header = _header(s, full, title, snapshot)
    with path.open("wb") as stream:
        header.tofile(stream)
        full.tofile(stream)


def fitted_signal(result, tracks):
    """Sum only the reported peaks and undo the fitted direct-axis calibration."""
    model = Model(
        result.spectrum,
        result.schedule,
        constant_amplitude=result.fit_options.get("constant_amplitude", False),
    )
    signal = np.zeros_like(result.spectrum.signal)
    for track in tracks:
        peak = result.peaks[track["track"] - 1]
        signal[:, peak.window] += model.render(peak)
    correction = result.calibration
    return Calibration(1 / correction.ratio, -correction.phase).apply(signal)


def snapshot_plane(result, tracks, j, rows):
    """Freeze fitted position, width and height at j for a virtual static HSQC.

    Construct a complete, ideal quadrature evolution at each fixed nitrogen
    frequency. A cosine window supplies the indirect linewidth. Heights already
    include any attenuation at the selected increment.
    """
    s = result.spectrum
    pairs, width = s.signal.shape
    phase = 2j * np.pi * np.arange(pairs) / pairs
    signal = np.zeros_like(s.signal)
    columns = np.arange(width)
    g = result.schedule.fraction[j]
    for track in tracks:
        peak = result.peaks[track["track"] - 1]
        trace = peak.trace
        half_width = (1 - g) * peak.params[4] + g * peak.params[5]
        offset = (columns[peak.window] - trace.x[j]) / half_width
        # A snapshot shows absorption, omitting residual phase and skew.
        line = line_shape(offset, peak.params[8]).values
        rotation = np.exp(phase * trace.f[j])
        signal[:, peak.window] += (trace.height[j] * rotation)[:, None] * line
    return replace(s, signal=signal, delay=0).conventional(size=rows)


def requested_frames(frames, count):
    """Validate a frame selection before running the networks."""
    if frames == "all":
        return list(range(count))
    if frames in (None, "auto"):
        return None
    try:
        indices = {int(field) for field in frames.split(",")}
    except ValueError as exc:
        raise ValueError("--frames needs auto, all or comma-separated indices") from exc
    if min(indices) < 0 or max(indices) >= count:
        raise ValueError(f"--frames must be within 0 to {count - 1}")
    return sorted(indices)


def frame_indices(fraction, hot):
    """Cover both acquisition time and rapid changes on each thermal leg."""
    last = len(fraction) - 1
    indices = {hot, *map(round, np.linspace(0, last, 5))}
    if np.allclose(fraction, np.linspace(0, 1, len(fraction))):
        return sorted(indices)
    for level in (0.25, 0.5, 0.75):
        indices.add(int(np.argmin(abs(fraction[: hot + 1] - level))))
        if hot < last:
            indices.add(hot + int(np.argmin(abs(fraction[hot:] - level))))
    return sorted(indices)


def sparky_label(label):
    """Put the nitrogen atom first for w1, preserving group and atom suffixes."""
    if not label:
        return "?-?"
    reverse = re.fullmatch(r"([a-zA-Z]*\d+)(H\w*)-(N\w*)", label)
    if reverse:
        group, proton, nitrogen = reverse.groups()
        return f"{group}{nitrogen}-{proton}"
    if re.fullmatch(r"[a-zA-Z]*\d+N\w*-(?:[a-zA-Z]*\d+)?H\w*", label):
        return label
    return "?-?"  # avoid inventing atoms for malformed or non-HSQC labels


def write_sparky(path, tracks, j):
    """Write all keypoints, with a persistent track number in the peak note."""
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"{'Assignment':>16} {'w1':>13} {'w2':>13}   Note\n\n")
        for track in tracks:
            original = track["assignment"]
            label = sparky_label(original)
            note = f"track={track['track']}"
            if original and label != original:
                note += f" source={original}"
            h, n = track["h"][j], track["n"][j]
            stream.write(f"{label:>16} {n:13.8f} {h:13.8f}   {note}\n")


def reconstruct(folder, raw, result, tracks, frames=None):
    """Export the moving acquisition, selected static views and every peak list."""
    hot = result.hot_index
    g = result.schedule.fraction
    indices = frame_indices(g, hot) if frames is None else frames
    rows = max(1024, 1 << (len(g) - 1).bit_length())
    signal = fitted_signal(result, tracks)
    predicted = replace(raw, signal=signal).conventional(size=rows)
    write_ft2(folder / "reconstructed.ft2", raw, predicted, "HSQC fitted acquisition")
    # Compare like-for-like transforms across the modelled window. In the
    # measured FT1, completely missing quadrature pairs are filled with zeros.
    observed = raw.conventional(size=rows)
    correlation = None
    if np.ptp(predicted) and np.ptp(observed):
        correlation = float(np.corrcoef(observed.ravel(), predicted.ravel())[0, 1])

    subdir = folder / "keypoints"
    subdir.mkdir(exist_ok=True)
    measured = np.any(raw.signal, axis=1)
    with (folder / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["increment", "measured", "t1_s", "fraction", "hot", "peak_list", "ft2"]
        )
        for j, t in enumerate(raw.t1):
            stem = f"keypoints/t{j:03d}"
            write_sparky(folder / f"{stem}.list", tracks, j)
            filename = ""
            if j in indices:
                filename = f"{stem}.ft2"
                plane = snapshot_plane(result, tracks, j, rows)
                write_ft2(
                    folder / filename,
                    raw,
                    plane,
                    f"HSQC model increment {j}",
                    snapshot=True,
                )
            writer.writerow(
                [j, measured[j], t, g[j], j == hot, f"{stem}.list", filename]
            )

    target = raw.signal[measured]
    error = np.sum(abs(target - signal[measured]) ** 2)
    return {
        "snapshots": indices,
        "fitted_energy": float(1 - error / np.sum(abs(target) ** 2)),
        "ft2_r": correlation,
    }
