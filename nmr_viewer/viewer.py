"""Generate a self-contained, offline viewer with measured 1H traces."""

import base64
import json
from importlib.resources import files

import numpy as np


def _compact(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def encode_magnitude(values):
    # This log-scaled image is for inspection only. Fits use complex samples.
    magnitude = np.maximum(values - 1, 0)
    limit = max(np.percentile(magnitude, 99.95), 1)
    image = np.clip(np.log1p(magnitude) / np.log1p(limit), 0, 1)
    return base64.b64encode((image * 255).astype("u1").tobytes()).decode("ascii")


def scan_panel(result, summary, tracks):
    """Embed the observed signal and the displayed trajectories in one panel."""
    s = result.spectrum
    return dict(
        meta={k: _compact(v) for k, v in summary.items()},
        tracks=tracks,
        g=result.schedule.fraction.tolist(),
        t1=(s.t1 * 1000).tolist(),
        left=s.h_left,
        step=s.h_step,
        width=s.signal.shape[1],
        pixels=encode_magnitude(abs(s.signal)),
        measured=np.any(s.signal, axis=1).tolist(),
    )


def write_viewer(folder, panels):
    """Keep the editable assets separate and ship one offline document."""
    assets = files("nmr_viewer")
    template = assets.joinpath("viewer.html").read_text(encoding="utf-8")
    for marker, name in (("__STYLE__", "viewer.css"), ("__SCRIPT__", "viewer.js")):
        template = template.replace(
            marker, assets.joinpath(name).read_text(encoding="utf-8")
        )
    data = json.dumps(panels, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    (folder / "index.html").write_text(
        template.replace("__RUNS__", data), encoding="utf-8"
    )
