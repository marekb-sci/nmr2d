"""Use the synthetic-trained detector on one calibrated FT1 acquisition."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .detection import Seed
from .fit import Trace


@lru_cache(maxsize=2)
def _read_weights(path, modified):
    import torch

    from nmr_learning.network import load_detector

    try:
        model, threshold = load_detector(path)
        return model.to(memory_format=torch.channels_last), threshold
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid trajectory detector {path}. {exc}") from exc


def detect(spectrum, schedule, weights, threshold=None):
    """Return network endpoints in direct pixels and native indirect bins."""
    try:
        import torch

        from nmr_learning.features import Acquisition, project
        from nmr_learning.network import decode
    except ModuleNotFoundError as exc:
        raise ValueError(
            "Neural inference needs PyTorch. Install it with "
            "uv pip install --torch-backend cpu 'torch>=2.4'"
        ) from exc
    path = Path(weights).resolve()
    model, default = _read_weights(path, path.stat().st_mtime_ns)
    threshold = default if threshold is None else threshold
    if not 0 < threshold < 1:
        raise ValueError("The score threshold must be between zero and one")
    with torch.inference_mode():
        signal = torch.as_tensor(spectrum.signal, dtype=torch.complex64)[None]
        scan = Acquisition(
            torch.as_tensor(schedule.fraction, dtype=torch.float32)[None],
            torch.tensor([schedule.shift], dtype=torch.float32),
            torch.tensor([spectrum.delay], dtype=torch.float32),
            torch.tensor([spectrum.n_step], dtype=torch.float32),
            torch.any(signal != 0, dim=2),
        )
        features = project(signal, scan).contiguous(memory_format=torch.channels_last)
        prediction = model(features)
        if not torch.isfinite(prediction).all():
            raise ValueError("Non-finite network output")
        (tracks,) = decode(prediction, scan, threshold)
    seeds = []
    for x0, f0, x1, f1, height, score in tracks.tolist():
        if min(x0, x1) >= 0 and max(x0, x1) < spectrum.signal.shape[1]:
            seeds.append(Seed(x0, x1, f0, f1, height, score))
    return sorted(seeds, key=lambda s: -s.height), threshold


def initialize(model, seeds):
    """Render all CNN predictions with a nominal line and the scan envelope."""
    residual = model.spectrum.signal.copy()
    peaks = []
    for seed in seeds:
        peak = model.new_peak(seed)
        signal = model.render(peak)
        peak.strength = float(
            np.sqrt(np.sum(model.weights[:, None] * abs(signal) ** 2))
        )
        residual[:, peak.window] -= signal
        peaks.append(peak)
    return peaks, residual


@lru_cache(maxsize=2)
def _read_temporal(path, modified):
    from nmr_learning.sequence import load

    try:
        return load(path)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid trajectory network {path}. {exc}") from exc


def _sample_windows(data, center, radius):
    """Linearly interpolate around a moving peak. Zero pad outside the window."""
    index = center[:, None] + np.arange(-radius, radius + 1)
    valid = (index >= 0) & (index <= data.shape[1] - 1)
    left = np.floor(index).astype(int).clip(0, data.shape[1] - 2)
    row = np.arange(len(center))[:, None]
    low, high = data[row, left], data[row, left + 1]
    return (low + (index - left) * (high - low)) * valid


def temporal_inputs(model, peaks, residual=None):
    """Extract aligned windows, coarse positions and scales for one acquisition.

    For a refined fit, subtract already modelled neighbours before sampling
    the local signal. Direct network inference uses the original observations.
    """
    import torch

    from nmr_learning.sequence import RADIUS, features

    s = model.spectrum
    n = len(s.signal)
    count = len(peaks)
    lines = np.empty((count, n, 2 * RADIUS + 1), dtype=np.complex64)
    positions = np.empty((count, 2, n))
    scale = np.empty(count)
    for i, peak in enumerate(peaks):
        x, f = positions[i]
        x[:] = model.mix @ peak.params[:2]
        f[:] = model.mix @ peak.params[2:4]
        scale[i] = max(0.3, (model.basis @ peak.coefficients).mean())
        local = s.signal[:, peak.window]
        if residual is not None:
            local = residual[:, peak.window] + model.render(peak)
        patch = _sample_windows(local, x - peak.window.start, RADIUS)
        lines[i] = patch * np.exp(-1j * s.phase * f)[:, None]

    def repeated(a):
        return torch.as_tensor(a, dtype=torch.float32).expand(count, -1)

    inputs = features(
        torch.from_numpy(lines),
        repeated(model.schedule.fraction),
        repeated(s.phase / s.n_step),
        torch.as_tensor(scale, dtype=torch.float32),
        repeated(model.weights > 0).bool(),
    )
    return inputs, positions, scale


def predict_curves(model, peaks, weights, residual=None):
    """Predict per-pair positions and heights around coarse peak estimates."""
    import torch

    from nmr_learning.sequence import N_SCALE, X_SCALE

    path = Path(weights).resolve()
    network = _read_temporal(path, path.stat().st_mtime_ns)
    if not peaks:
        return
    s = model.spectrum
    with torch.inference_mode():
        inputs, positions, scale = temporal_inputs(model, peaks, residual)
        prediction = network(inputs).numpy()
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite trajectory network output")
    for i, peak in enumerate(peaks):
        dx, dn, log_height = prediction[i].astype(float)
        x, f = positions[i]
        peak.proposal = Trace(
            x + dx * X_SCALE,
            f + dn * (N_SCALE / s.n_step),
            scale[i] * np.exp(log_height.clip(-5, 5)),
        )


def direct_curves(model, peaks, weights):
    """Render the two networks' outputs without optimizing any parameters."""
    predict_curves(model, peaks, weights)
    residual = model.spectrum.signal.copy()
    for peak in peaks:
        peak.trace = peak.proposal
        signal = model.render(peak)
        peak.strength = float(
            np.sqrt(np.sum(model.weights[:, None] * abs(signal) ** 2))
        )
        residual[:, peak.window] -= signal
    if peaks:
        model.pool_line_shapes(peaks, residual)
    return residual
