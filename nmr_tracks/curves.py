"""Fit intermediate coordinates and independent height curves to the complex data."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from .fit import Trace, line_shape


def _splines(u, count):
    """Clamped cubic splines have nonnegative weights summing to one."""
    interior = np.linspace(0, 1, count - 2)
    knots = np.r_[np.zeros(3), interior, np.ones(3)]
    return BSpline.design_matrix(u, knots, 3).toarray()


def position_count(n, requested=None):
    """Cubic control points per position axis, independent of the sampling grid."""
    if requested is None:
        return max(6, round(n / 9) + 3)
    if not isinstance(requested, int) or not 4 <= requested <= n:
        raise ValueError(f"Use between 4 and {n} position control points")
    return requested


def _penalty(count, scale, bend):
    """Penalize large departures and sharp changes of slope."""
    eye = np.eye(count)
    second = np.diff(eye, n=2, axis=0)
    return eye / scale**2 + second.T @ second / bend**2


def departure_penalty(basis, mix):
    """Penalize departures from a straight line in temperature, not in time.

    The baseline positions already lie in the span of the two columns of
    mix. Project only the spline corrections. Give the same RMS departure a
    cost proportional to the number of coefficients on either sampling grid.
    """
    projection = mix @ np.linalg.lstsq(mix, basis, rcond=None)[0]
    departures = basis - projection
    rows, columns = basis.shape
    return (columns / rows) * (departures.T @ departures)


@dataclass
class State:
    """Spline coefficients relative to the endpoint fit for a single peak."""

    dx: np.ndarray
    dn: np.ndarray
    height: np.ndarray
    shape: np.ndarray
    phase: float
    signal: np.ndarray
    n_prior: np.ndarray
    phase_center: np.ndarray
    sigma: float
    weight: np.ndarray
    departure_weight: float


class CurveModel:
    def __init__(
        self,
        model,
        trajectory_weights=None,
        position_points=None,
        departure_ppm=None,
        adaptive_departure=False,
    ):
        self.model = model
        self.trajectory_weights = trajectory_weights
        self.states = {}
        s = model.spectrum
        n = len(s.signal)
        g = model.schedule.fraction
        t = np.linspace(0, 1, n)
        # Keep distinct knots on heating and cooling. Add resolution where
        # temperature changes rapidly, while still resolving plateau motion.
        distance = t + 0.6 * np.r_[0, np.cumsum(abs(np.diff(g)))]
        u = distance / distance[-1]
        k = position_count(n, position_points)
        self.position = _splines(u, k)
        self.intensity = (
            np.ones((n, 1))
            if model.constant_amplitude
            else _splines(t, max(6, round(n / 6) + 3))
        )
        m = self.intensity.shape[1]
        self.to_position = np.linalg.pinv(self.position)
        self.project = np.linalg.pinv(self.intensity)
        self.phase = s.phase
        self.weight = model.weights.copy()
        if self.weight[0]:
            self.weight[0] = 0.05
        self.n_design = np.column_stack(
            (self.position * (self.phase / s.n_step)[:, None], np.ones(n))
        )
        self.real_prior = np.zeros((k + m + 4, k + m + 4))
        self.real_prior[:k, :k] = _penalty(k, 1.25, 0.30)
        self.real_prior[k:-4, k:-4] = _penalty(m, 10, 0.12)
        self.real_prior[-4:, -4:] = np.diag(1 / np.array([0.3, 0.3, 0.06, 0.18]) ** 2)
        self.stationary = model.schedule.kind == "stationary"
        self.adaptive_departure = adaptive_departure
        self.scan_evidence = 0.0
        self.h_departure = None
        self.n_departure = None
        if departure_ppm is not None:
            scales = np.asarray(departure_ppm, dtype=float)
            if scales.shape != (2,) or not np.isfinite(scales).all() or min(scales) < 0:
                raise ValueError("Use two nonnegative departure scales in ppm")
            h_sd, n_sd = scales
            penalty = departure_penalty(self.position, model.mix)
            if h_sd:
                # The proton position is parameterized in direct pixels.
                direct = penalty * (s.h_step / h_sd) ** 2
                if adaptive_departure:
                    self.h_departure = direct
                else:
                    self.real_prior[:k, :k] += direct
            if n_sd:
                self.n_departure = penalty / n_sd**2

    def evidence(self, peak, residual):
        """Check for coherent deviations of the complex line from its initial fit."""
        line, _, _, rotation = self.model.components(peak)
        local = residual[:, peak.window] * rotation.conj()[:, None]
        valid = self.weight == 1

        def projection(basis):
            return (np.sum(local * basis, axis=1) / np.linalg.norm(basis, axis=1))[
                valid
            ]

        slope = projection(line.slope(peak.params[8], peak.params[6]))
        phase = projection(line.values).imag

        # A small shift changes the real slope projection and the imaginary
        # line projection. Use the other quadrature as a local noise estimate.
        def rms(trace):
            return np.sqrt(np.mean(trace**2))

        data = np.column_stack((slope.real, phase))
        noise = max(1, rms(slope.imag), rms(np.diff(data, axis=0)) / np.sqrt(2))
        return np.clip((rms(data) / noise - 1.3) / 1.25, 0, 1)

    def start(self, peak, residual, confidence=None):
        k = self.position.shape[1]
        amplitude = self.model.basis @ peak.coefficients
        if confidence is None:
            confidence = self.evidence(peak, residual)
        departure_weight = 1.0
        if self.adaptive_departure:
            departure_weight = (1 - max(self.scan_evidence, confidence)) ** 2
        size = max(1, peak.height)
        sigma = max(
            1.4,
            0.04 * size,
            min(0.18 - 0.10 * confidence, 0.6 * peak.relative_noise) * size,
        )
        prior = np.zeros((k + 1, k + 1))
        prior[:k, :k] = _penalty(
            k, 0.055 + 0.18 * confidence, 0.009 + 0.014 * confidence
        )
        prior[-1, -1] = 1 / (0.08 - 0.06 * confidence) ** 2
        prior[0, 0] += 1 / (0.012 + 0.35 * confidence**2) ** 2
        weight = self.weight.copy()
        if weight[0]:
            weight[0] += 0.45 * confidence
        dx, dn = np.zeros(k), np.zeros(k)
        center = np.r_[np.zeros(k), (1 - confidence) * peak.params[7]]
        if peak.proposal is not None:
            proposal = peak.proposal
            dx = self.to_position @ (proposal.x - self.model.mix @ peak.params[:2])
            delta_f = proposal.f - self.model.mix @ peak.params[2:4]
            dn = self.model.spectrum.n_step * (self.to_position @ delta_f)
            amplitude = proposal.height
            # At short indirect times the frequency has little phase leverage.
            # Blend the learned shape with the coarse result in this direction.
            center[:-1] = (0.20 + 0.7 * confidence) * dn
            prior[0, 0] += 1 / 0.06**2
        if self.n_departure is not None and departure_weight:
            # The extra precision is centered on zero departure, not on the
            # neural proposal. Preserve the old linear term in the objective.
            linear = prior @ center
            prior[:k, :k] += self.n_departure * departure_weight
            center = np.linalg.solve(prior, linear)
        return State(
            dx,
            dn,
            np.maximum(0, self.project @ amplitude),
            peak.params[[4, 5, 6, 8]],
            peak.params[7],
            self.model.render(peak),
            prior,
            center,
            sigma,
            weight,
            departure_weight,
        )

    def components(self, peak, state):
        model = self.model
        x = model.mix @ peak.params[:2] + self.position @ state.dx
        f = (
            model.mix @ peak.params[2:4]
            + self.position @ state.dn / model.spectrum.n_step
        )
        amp = self.intensity @ state.height
        width = model.mix @ state.shape[:2]
        offset = (model.columns[peak.window] - x[:, None]) / width[:, None]
        line = line_shape(offset, state.shape[3], state.shape[2])
        rot = np.exp(1j * (self.phase * f + state.phase))
        return x, f, amp, width, line, rot

    def unwrap(self, state, aligned, line, sigma):
        """Check for a missed phase turn, using only observed, resolved samples."""
        z = np.sum(aligned * line, axis=1) / np.linalg.norm(line, axis=1)
        mask = (self.weight > 0) & (abs(z) > 3 * sigma)
        if mask.sum() < 8:
            return
        design = self.n_design[mask]
        old = np.r_[state.dn, state.phase]
        phase = np.angle(z[mask]) + design @ old
        candidate = np.unwrap(phase)
        if np.max(abs(candidate - design @ old)) < 1:
            return
        weight = state.weight[mask] * (abs(z[mask]) / sigma) ** 2
        lhs = (design.T * weight) @ design + state.n_prior
        rhs = design.T @ (weight * candidate) + state.n_prior @ state.phase_center
        proposed = np.linalg.solve(lhs, rhs)
        if abs(proposed[-1]) > 0.4 or abs(proposed[:-1]).max() > 0.6:
            return

        def loss(params):
            # Compare wrapped phases after projecting onto a positive line.
            coherence = np.maximum(0, np.cos(phase - design @ params))
            delta = params - state.phase_center
            return weight @ (1 - coherence**2) + delta @ state.n_prior @ delta

        if loss(proposed) < loss(old):
            state.dn = proposed[:-1]
            state.phase = proposed[-1]

    def step(self, peak, state, data, check_phase=False):
        """One damped Gauss-Newton step with all other peaks subtracted."""
        model = self.model
        _, _, amp, width, line, rot = self.components(peak, state)
        weight = state.weight
        size = max(1.0, peak.height)
        sigma = state.sigma
        if check_phase and not (self.stationary or model.fixed_n):
            self.unwrap(state, data * rot.conj()[:, None], line.values, sigma)
            _, _, _, _, _, rot = self.components(peak, state)
        aligned = data * rot.conj()[:, None]
        signal = amp[:, None] * line.values
        error = aligned.real - signal
        # In a frame rotating with the peak, displacement along nitrogen
        # affects the imaginary residual. Position, width and height in the
        # direct dimension affect the real residual.
        k = len(state.dx)
        slope = (amp / width)[:, None] * line.slope(state.shape[3], state.shape[2])
        shape = np.stack(
            (
                amp[:, None] * line.z * line.lorentz,
                amp[:, None] * (line.gaussian - line.lorentz),
            )
        )
        jac = np.concatenate(
            (
                self.position.T[:, :, None] * slope,
                self.intensity.T[:, :, None] * (line.values * size),
                model.mix.T[:, :, None] * (slope * line.z),
                shape,
            )
        ).reshape(len(self.real_prior), -1)
        if self.stationary:
            jac[:k] = 0
        w = np.broadcast_to(weight[:, None], error.shape).ravel()
        prior = self.real_prior * sigma**2
        if self.h_departure is not None and state.departure_weight:
            prior[:k, :k] += self.h_departure * (state.departure_weight * sigma**2)
        difference = np.r_[
            state.dx, state.height / size, state.shape - peak.params[[4, 5, 6, 8]]
        ]
        normal = (jac * w) @ jac.T + prior
        rhs = jac @ (w * error.ravel()) - prior @ difference
        real_step = np.linalg.solve(normal, rhs)

        phase_step = np.zeros(k + 1)
        if not (model.fixed_n or self.stationary):
            power = weight * np.sum(signal**2, axis=1)
            phase_error = weight * np.sum(signal * aligned.imag, axis=1)
            prior = state.n_prior * sigma**2
            normal = (self.n_design.T * power) @ self.n_design + prior
            difference = np.r_[state.dn, state.phase] - state.phase_center
            rhs = self.n_design.T @ phase_error - prior @ difference
            phase_step = np.linalg.solve(normal, rhs)

        # Limit the movement per iteration to stay on the same resonance.
        scale = max(
            1,
            abs(self.position @ real_step[:k]).max() / 1.4,
            abs(self.n_design @ phase_step).max() / 0.8,
        )
        state.dx = np.clip(state.dx + real_step[:k] / scale, -7, 7)
        state.height = np.maximum(0, state.height + size * real_step[k:-4] / scale)
        state.shape += real_step[-4:] / scale
        state.shape[:2] = state.shape[:2].clip(0.7, 4.5)
        state.shape[2] = state.shape[2].clip(-0.4, 0.4)
        state.shape[3] = state.shape[3].clip(0, 1)
        state.dn = np.clip(state.dn + phase_step[:k] / scale, -0.6, 0.6)
        state.phase = np.clip(state.phase + phase_step[-1] / scale, -0.4, 0.4)
        _, _, amplitude, _, profile, rotation = self.components(peak, state)
        state.signal = profile.values * (amplitude * rotation)[:, None]

    def fit(self, peaks, residual, steps):
        """Refit in order of signal strength with all neighbours removed."""
        new = [peak for peak in peaks if peak not in self.states]
        if self.trajectory_weights is not None and (new or not self.states):
            from .neural import predict_curves

            predict_curves(self.model, new, self.trajectory_weights, residual)
        scores = {}
        if self.adaptive_departure and new and not self.states:
            # Estimate shared misfit on the first candidate set only. A
            # coherent departure at many peaks weakens the preference even
            # for a site whose own motion is poorly resolved.
            scores = {p: self.evidence(p, residual) for p in new}
            self.scan_evidence = float(np.quantile(list(scores.values()), 0.90))
        for peak in new:
            self.states[peak] = self.start(peak, residual, scores.get(peak))
        for iteration in range(steps):
            for peak in peaks:
                state = self.states[peak]
                local = residual[:, peak.window]
                local += state.signal
                self.step(peak, state, local, check_phase=iteration in (1, 4))
                local -= state.signal

    def _measure(self, peaks, residual):
        for peak in peaks:
            state = self.states[peak]
            _, _, amp, _, line, _ = self.components(peak, state)
            projection = np.sum(residual[:, peak.window] * line.values, axis=1)
            projection /= np.linalg.norm(line.values, axis=1)
            noise = np.median(abs(projection[self.weight > 0])) / np.sqrt(2 * np.log(2))
            peak.relative_noise = float(max(1, noise) / max(amp.mean(), 1e-8))
            power = np.sum(abs(state.signal) ** 2, axis=1)
            peak.strength = float(np.sqrt(self.weight @ power))
            yield peak, max(1, noise)

    def finish(self, peaks, residual, min_height):
        """Prune weak traces, update the remaining fit and save the full curves."""
        count = len(peaks)
        minimum = min_height * np.sqrt(len(residual))
        for peak, noise in self._measure(peaks.copy(), residual):
            if peak.strength < max(7 * noise, minimum):
                residual[:, peak.window] += self.states[peak].signal
                peaks.remove(peak)
        if len(peaks) < count:
            self.fit(peaks, residual, 3)
        self.save_traces(peaks, residual)
        peaks.sort(key=lambda p: -p.strength)

    def save_traces(self, peaks, residual):
        """Materialize fitted paths without changing candidate IDs or membership."""
        for peak, _ in self._measure(peaks, residual):
            state = self.states[peak]
            x, f, amp, _, _, _ = self.components(peak, state)
            peak.params[[4, 5, 6, 8]] = state.shape
            peak.params[7] = state.phase
            peak.trace = Trace(x, f, amp)
