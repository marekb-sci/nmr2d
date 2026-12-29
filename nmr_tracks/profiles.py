"""Estimate small, reproducible deviations from the fitted direct-axis profiles."""

import numpy as np


def basis(offset, symmetric):
    """Piecewise linear shoulders with a fixed center and finite support, in pixels."""
    knots = np.arange(1, 9)
    if symmetric:
        offset = abs(offset)
    else:
        knots = np.r_[-knots[::-1], knots]
    return np.maximum(0, 1 - abs(offset[..., None] - knots))


def interpolate(offset, coefficients):
    """Interpolate the signed correction between integer offsets, with zero tails."""
    return np.interp(offset, np.arange(-9, 10), coefficients)


def corrections(result, scale, *, symmetric=False):
    """Fit one small profile per peak, shared across all observed increments."""
    s = result.spectrum
    columns = np.arange(s.signal.shape[1])
    residual = s.signal - result.prediction
    weight = np.any(s.signal, axis=1).astype(float)
    weight[0] *= 0.01
    root = np.sqrt(weight[:, None])
    # Work in descending signal strength. All tracks contribute to the fit
    # regardless of the confidence cut used later for reporting.
    for peak in result.peaks:
        trace = peak.trace
        offset = columns[peak.window] - trace.x[:, None]
        rotation = np.exp(1j * (s.phase * trace.f + peak.params[7]))[:, None]
        window = residual[:, peak.window]
        aligned = (window * rotation.conj()).real
        noise = max(1.0, peak.relative_noise * trace.height.mean())
        design = basis(offset, symmetric) * trace.height[:, None, None]
        a = (design * root[:, :, None]).reshape(-1, design.shape[-1])
        precision = (noise / scale) ** 2 * np.eye(a.shape[1])
        rhs = a.T @ (aligned * root).ravel()
        values = np.linalg.solve(a.T @ a + precision, rhs).clip(-0.15, 0.15)
        left, right = (values[::-1], values) if symmetric else np.split(values, 2)
        coefficients = np.r_[0, left, 0, right, 0]
        update = rotation * trace.height[:, None] * interpolate(offset, coefficients)
        window -= update
        yield peak, coefficients, update


def refine(result, scale):
    """Keep the original assignments, center heights and coordinates unchanged."""
    for peak, coefficients, update in corrections(result, scale):
        peak.line_correction = coefficients
        result.prediction[:, peak.window] += update
