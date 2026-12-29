"""Refine overlapping complex peak signals by block nonlinear least squares."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class Line:
    """Direct pseudo-Voigt profile with an optional dispersive component."""

    z: np.ndarray
    lorentz: np.ndarray
    gaussian: np.ndarray
    values: np.ndarray

    def slope(self, fraction, skew):
        """Negative derivative with respect to the offset in half widths."""
        z, lorentz = self.z, self.lorentz
        dl = (2 * z * (1 - fraction + skew * z) * lorentz - skew) * lorentz
        dg = 2 * np.log(2) * z * self.gaussian
        return dl + fraction * dg


def line_shape(z, fraction=0.5, skew=0.0):
    """Use a common half width for the two components of a windowed line."""
    square = z * z
    lorentz = 1 / (1 + square)
    gaussian = np.exp(-np.log(2) * square)
    values = (1 - fraction + skew * z) * lorentz + fraction * gaussian
    return Line(z, lorentz, gaussian, values)


@dataclass(frozen=True)
class Trace:
    """Direct pixels, native indirect bins and heights in acquisition order."""

    x: np.ndarray
    f: np.ndarray
    height: np.ndarray


@dataclass(eq=False)
class Peak:
    """Pack x0, x1, f0, f1, two widths, skew, phase, Gaussian fraction, and amplitudes."""

    params: np.ndarray
    window: slice
    origin: np.ndarray
    height: float
    strength: float = 0.0
    relative_noise: float = 0.0
    neural_score: float | None = None
    detection_pass: int = 1
    trace: Trace | None = None
    proposal: Trace | None = None
    line_correction: np.ndarray | None = None

    @property
    def x0(self):
        return self.params[0]

    @property
    def x1(self):
        return self.params[1]

    @property
    def f0(self):
        return self.params[2]

    @property
    def f1(self):
        return self.params[3]

    @property
    def coefficients(self):
        return self.params[9:]


def _envelope(signal):
    """Use the common attenuation as a starting point for individual amplitudes."""
    n, width = signal.shape
    power = np.sum(np.abs(signal) ** 2, axis=1)
    scale = np.sqrt(np.maximum(power - 2 * width, power * 0.1))
    rows = np.flatnonzero(power)
    scale = np.interp(np.arange(n), rows, scale[rows])
    scale[0] = scale[1]
    scale = gaussian_filter1d(scale, 3)
    scale /= max(np.mean(scale), 1e-10)
    # A few piecewise-linear coefficients allow peak-specific relaxation.
    knots = np.linspace(0, 1, 6)
    weight = 1 - abs(np.linspace(0, 1, n)[:, None] - knots) * (len(knots) - 1)
    return scale[:, None] * np.maximum(0, weight)


class Model:
    def __init__(self, spectrum, schedule, *, fixed_n=False, constant_amplitude=False):
        self.spectrum = spectrum
        self.schedule = schedule
        g = schedule.fraction
        self.mix = np.column_stack((1 - g, g))
        # For the 1H-only comparator, use one N frequency across the scan.
        self.fixed_n = fixed_n
        phase_mix = np.array([1.0, 0.0]) if fixed_n else self.mix
        self.angles = np.column_stack(
            (phase_mix * spectrum.phase[:, None], np.ones(len(g)))
        )
        self.constant_amplitude = constant_amplitude
        self.basis = (
            np.ones((len(g), 1)) if constant_amplitude else _envelope(spectrum.signal)
        )
        self.weights = np.ones(len(g))
        # Downweight the first pair to limit start-up and coherent overlap artifacts.
        self.weights[0] = 0.01
        self.weights[~np.any(spectrum.signal, axis=1)] = 0
        # The phase derivative for the starting N position is t1 * (1 - g).
        # Regularize when its norm falls below half that of a linear ramp on
        # the same observed pairs, regardless of how the curve was obtained.
        phase = spectrum.phase * (self.weights > 0)
        linear = np.linspace(0, 1, len(g))
        cold = np.linalg.norm(phase * (1 - g))
        self.weak_start = cold < 0.5 * np.linalg.norm(phase * (1 - linear))
        self.shape_center = 0.35
        self.phase_center = 0
        self.skew_center = 0
        self.width_center = 1.8
        self.phase_sd = 0.05
        self.n_sd = 0.18
        self.columns = np.arange(spectrum.signal.shape[1])

    def pool_line_shapes(self, peaks, residual):
        """Estimate nuisance parameters across strong peaks in this acquisition."""
        cutoff = 0.25 * max(peak.strength for peak in peaks)
        strong = [peak.params for peak in peaks if peak.strength > cutoff]
        if not strong:
            return  # A fixed candidate set can include only zero-height fits.
        typical = np.median(strong, axis=0)
        self.width_center = typical[4:6]
        self.skew_center = typical[6]
        self.phase_center = typical[7]
        self.shape_center = typical[8]
        # At small t1, a free phase is nearly indistinguishable from motion
        # of the initial N position. Regularize that direction more strongly.
        if self.weak_start:
            self.phase_sd = 0.012
            self.n_sd = max(0.08, 0.02 + 0.012 * abs(self.schedule.shift))
        else:
            self.phase_sd = 0.055
            self.n_sd = 0.2 + 0.01 * abs(self.schedule.shift)

        # Noise projected onto each peak also captures local model mismatch.
        # Shrink early N motion less for clean, well separated signals.
        for peak in peaks:
            line, _, _, _ = self.components(peak)
            projection = np.sum(residual[:, peak.window] * line.values, axis=1)
            projection /= np.linalg.norm(line.values, axis=1)
            measured = np.abs(projection[self.weights == 1])
            noise = np.median(measured) / np.sqrt(2 * np.log(2))
            peak.relative_noise = float(noise / peak.height)

    def new_peak(self, seed):
        params = np.array(
            [
                seed.x0,
                seed.x1,
                seed.f0,
                seed.f1,
                1.8,
                1.8,
                0,
                0,
                self.shape_center,
                *np.full(self.basis.shape[1], seed.height),
            ]
        )
        start = max(0, int(np.min(params[:2])) - 13)
        stop = min(len(self.columns), int(np.max(params[:2])) + 14)
        return Peak(
            params,
            slice(start, stop),
            params.copy(),
            seed.height,
            neural_score=seed.neural_score,
        )

    def components(self, peak):
        p = peak.params
        if peak.trace is None:
            x = self.mix @ p[:2]
            amplitude = self.basis @ peak.coefficients
            phase = self.angles @ p[[2, 3, 7]]
        else:
            x = peak.trace.x
            amplitude = peak.trace.height
            phase = self.spectrum.phase * peak.trace.f + p[7]
        width = self.mix @ p[4:6]
        z = (self.columns[peak.window] - x[:, None]) / width[:, None]
        line = line_shape(z, p[8], p[6])
        return line, width, amplitude, np.exp(1j * phase)

    def render(self, peak):
        line, _, amplitude, rotation = self.components(peak)
        values = line.values
        if peak.line_correction is not None:
            from .profiles import interpolate

            offset = self.columns[peak.window] - peak.trace.x[:, None]
            values = values + interpolate(offset, peak.line_correction)
        return values * (amplitude * rotation)[:, None]

    def _priors(self, peak, sigma):
        """Weak regularization in poorly constrained directions."""
        p = peak.params
        eye = np.eye(len(p))
        size = max(peak.height, 1)
        shift = self.schedule.shift
        h_sd = 2.5 + 0.65 * abs(shift)
        n_sd = self.n_sd / self.spectrum.n_step
        penalties = np.vstack(
            [
                (eye[1] - eye[0]) / h_sd,
                (eye[3] - eye[2]) / n_sd,
                eye[4:6] / 0.6,
                (eye[4] - eye[5]) / 0.6,
                eye[6] / 0.09,
                eye[7] / self.phase_sd,
                eye[8] / 0.28,
                np.diff(eye[9:], axis=0) / (size * 0.34),
                eye[9:] / size,
            ]
        )
        target = peak.origin.copy()
        target[1] = target[0] + shift
        target[3] = target[2]
        target[4:6] = self.width_center
        target[6] = self.skew_center
        target[7] = self.phase_center
        target[8] = self.shape_center
        precision = (penalties.T @ penalties) * sigma**2
        return precision, precision @ (target - p)

    def equations(self, peak, data, sigma):
        """Gauss-Newton equations in a frame co-rotating with this peak.

        The amplitude and line derivatives are real in this frame, the
        frequency and phase derivatives imaginary. Their cross terms vanish.
        """
        p = peak.params
        profile, width, amp, rotation = self.components(peak)
        z, line = profile.z, profile.values
        aligned = data * rotation.conj()[:, None]
        signal = amp[:, None] * line
        error = aligned.real - signal
        normal, rhs = self._priors(peak, sigma)

        lorentz, gaussian = profile.lorentz, profile.gaussian
        slope = (amp / width)[:, None] * profile.slope(p[8], p[6])
        mix = self.mix.T[:, :, None]
        jac = np.concatenate(
            [
                mix * slope,
                mix * (z * slope),
                (amp[:, None] * z * lorentz)[None],
                (amp[:, None] * (gaussian - lorentz))[None],
                self.basis.T[:, :, None] * line,
            ]
        )
        jac = jac.reshape(len(jac), -1)
        weighted = np.broadcast_to(self.weights[:, None], line.shape).ravel()
        real = np.r_[0, 1, 4, 5, 6, 8 : len(p)]
        normal[np.ix_(real, real)] += (jac * weighted) @ jac.T
        rhs[real] += jac @ (weighted * error.ravel())

        imag = [2, 3, 7]
        power = self.weights * np.sum(signal**2, axis=1)
        phase_error = self.weights * np.sum(signal * aligned.imag, axis=1)
        normal[np.ix_(imag, imag)] += (self.angles.T * power) @ self.angles
        rhs[imag] += self.angles.T @ phase_error
        return normal, rhs

    def refine(self, peak, data, steps, damping):
        p = peak.params
        if damping is None:
            if self.weak_start:
                damping = np.clip(2 * peak.relative_noise, 0.05, 0.55)
            else:
                damping = np.clip(peak.relative_noise, 0.075, 0.26)
        sigma = max(1.7, peak.height * damping)
        max_df = 0.6 / self.spectrum.n_step
        limits = np.array([6, 6, max_df, max_df])
        for _ in range(steps):
            # A candidate with zero amplitude no longer has identifiable positions.
            if not np.any(p[9:]):
                break
            normal, rhs = self.equations(peak, data, sigma)
            normal.flat[:: len(p) + 1] += 1e-8
            delta = np.linalg.solve(normal, rhs)
            # Limit a single step to about one line width or a radian of phase.
            scale = max(
                1,
                np.max(abs(delta[:2])) / 1.5,
                np.max(abs(self.angles @ delta[[2, 3, 7]])),
            )
            p += delta / scale
            p[:4] = np.clip(p[:4], peak.origin[:4] - limits, peak.origin[:4] + limits)
            if self.fixed_n:
                p[3] = p[2]
            p[4:6] = p[4:6].clip(0.7, 4.5)
            p[6:8] = p[6:8].clip(-0.4, 0.4)
            p[8] = np.clip(p[8], 0, 1)
            p[9:] = np.maximum(0, p[9:])
        fitted = self.render(peak)
        peak.strength = float(np.sqrt(np.sum(self.weights[:, None] * abs(fitted) ** 2)))
        return fitted
