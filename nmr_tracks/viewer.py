"""Generate a self-contained, offline viewer with measured 1H traces."""

import base64
import json
from importlib.resources import files

import numpy as np


def stable_contours(plane):
    """Embed ppm coordinates once per control, shared by all relevant scans."""
    from contourpy import contour_generator

    generator = contour_generator(x=plane.h, y=plane.n, z=plane.signal)
    return [
        [path.round(4).ravel().tolist() for path in generator.lines(level)]
        for level in (1, 2, 4, 8)
    ]


def _compact(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def scan_panel(result, summary, tracks, temperature_rms=None):
    """Embed the observed signal and the displayed trajectories in one panel."""
    s = result.spectrum
    magnitude = np.maximum(abs(s.signal) - 1, 0)
    # This log-scaled image is for inspection only. Fits use complex samples.
    limit = max(np.percentile(magnitude, 99.95), 1)
    image = np.clip(np.log1p(magnitude) / np.log1p(limit), 0, 1)
    pixels = base64.b64encode((image * 255).astype("u1").tobytes()).decode("ascii")
    return dict(
        meta={k: _compact(v) for k, v in summary.items()},
        tracks=tracks,
        g=result.schedule.fraction.tolist(),
        t1=(s.t1 * 1000).tolist(),
        temperatureRms=temperature_rms,
        left=s.h_left,
        step=s.h_step,
        width=s.signal.shape[1],
        pixels=pixels,
        measured=np.any(s.signal, axis=1).tolist(),
    )


def panel(result, tables, references):
    tracks = []
    for i, row in enumerate(tables.peaks):
        label = row["assignment"]
        track = {k: _compact(v) for k, v in row.items() if k != "experiment"}
        track["refs"] = [
            [temp, *points[label]]
            for temp, points in sorted(references.items())
            if label and label in points
        ]
        if (
            tables.trajectory_rms is not None
            and row["fold_recovery"] * tables.summary["folds"] >= 2
        ):
            track["rms"] = tables.trajectory_rms[i].T.round(5).tolist()
            if result.paths is not None:
                track["heightRms"] = tables.height_rms[i].round(4).tolist()
        if result.paths is not None:
            track["h"] = result.paths[i, :, 0].round(7).tolist()
            track["n"] = result.paths[i, :, 1].round(7).tolist()
            track["height"] = result.amplitudes[i].round(5).tolist()
        if tables.network is not None:
            track["network"] = tables.network[i].T.round(6).tolist()
        tracks.append(track)

    temp_rms = [r["fold_rms_nominal_c"] for r in tables.increments]
    rms = np.round(temp_rms, 4).tolist() if any(temp_rms) else None
    return scan_panel(result, tables.summary, tracks, rms)


def write_viewer(folder, panels):
    template = files("nmr_tracks").joinpath("viewer.html").read_text(encoding="utf-8")
    data = json.dumps(panels, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    (folder / "index.html").write_text(
        template.replace("__RUNS__", data), encoding="utf-8"
    )
