"""Find tracks without requiring a stable spectrum or a peak list."""

from dataclasses import dataclass, field, replace

import numpy as np

from .detection import search
from .fit import Model, Peak
from .spectrum import Calibration, Spectrum, calibrate
from .temperature import Schedule, infer_schedule

CURVE_THRESHOLD = 0.52
COMPANION_THRESHOLD = 0.8


def _hot_index(g):
    """First hottest pair on a cycle, final pair on a monotone ramp."""
    return len(g) - 1 if g[-1] == g.max() else int(g.argmax())


@dataclass
class Result:
    spectrum: Spectrum
    schedule: Schedule
    calibration: Calibration
    peaks: list[Peak]
    prediction: np.ndarray
    amplitudes: list[np.ndarray]
    method: str = "physics"
    score_threshold: float | None = None
    residual_threshold: float | None = None
    fit_options: dict = field(default_factory=dict, repr=False)
    paths: np.ndarray | None = field(default=None, repr=False)

    @property
    def hot_index(self):
        return _hot_index(self.schedule.fraction)

    def endpoints(self):
        """One row per peak, ordered as H start, N start, H hot, N hot in ppm."""
        if self.paths is not None:
            return np.column_stack((self.paths[:, 0], self.paths[:, self.hot_index]))
        s = self.spectrum
        return np.array(
            [
                (s.proton(p.x0), s.nitrogen(p.f0), s.proton(p.x1), s.nitrogen(p.f1))
                for p in self.peaks
            ]
        ).reshape(-1, 4)

    def coordinates(self):
        """Return peak by increment by (1H, 15N) in acquisition order."""
        if self.paths is not None:
            return self.paths.copy()
        points = self.endpoints()
        delta = points[:, 2:] - points[:, :2]
        return points[:, None, :2] + self.schedule.fraction[:, None] * delta[:, None, :]

    def at_fraction(self, fraction):
        """Position at a reference temperature on the ascending branch."""
        if self.paths is None:
            points = self.endpoints()
            return points[:, :2] + fraction * (points[:, 2:] - points[:, :2])
        g = self.schedule.fraction
        if fraction <= g[0]:
            return self.paths[:, 0]
        if fraction >= g.max():
            return self.paths[:, self.hot_index]
        j = int(np.argmax(g >= fraction))
        weight = (fraction - g[j - 1]) / (g[j] - g[j - 1])
        return (1 - weight) * self.paths[:, j - 1] + weight * self.paths[:, j]

    def heights(self):
        """Peak by increment heights in receiver noise units."""
        return np.asarray(self.amplitudes).reshape(
            len(self.peaks), len(self.schedule.fraction)
        )

    def network_traces(self):
        """Temporal proposals before the spline fit, in ppm and noise units."""
        if self.method not in ("temporal", "temporal_fixed", "temporal_refined"):
            return None
        s = self.spectrum
        output = np.empty((len(self.peaks), len(s.signal), 3))
        for values, peak in zip(output, self.peaks, strict=True):
            proposal = peak.proposal
            values[:, 0] = s.proton(proposal.x)
            values[:, 1] = s.nitrogen(proposal.f)
            values[:, 2] = proposal.height
        return output


def track_flags(peak, bins):
    """Flag properties of a raw fit before naming or validation."""
    flags = []
    if peak.relative_noise > 0.8:
        flags.append("weak_signal")
    if np.any(peak.params[4:6] <= 0.71) or np.any(peak.params[4:6] >= 4.49):
        flags.append("width_limit")
    f = peak.trace.f if peak.trace is not None else np.array([peak.f0, peak.f1])
    if np.max(abs(f)) >= bins / 2:
        flags.append("possible_n_alias")
    return "|".join(flags)


def _pursue(model, residual, peaks, threshold, seeds=None):
    """Add peaks in order of coherent height, discounting explained signal."""
    if seeds is None:
        seeds = search(model.spectrum, model.schedule, residual, fixed_n=model.fixed_n)
    minimum = threshold * np.sqrt(len(residual)) * 1.45
    weights = model.weights[:, None]
    for seed in seeds:
        if seed.height < threshold:
            break
        if min(seed.x0, seed.x1) < 0 or max(seed.x0, seed.x1) >= residual.shape[1]:
            continue
        peak = model.new_peak(seed)
        local = residual[:, peak.window]
        template = model.render(peak)
        projection = np.vdot(template * weights, local).real
        scale = projection / np.vdot(template * weights, template).real
        if scale < 0.48:
            continue
        peak.coefficients[:] *= scale
        fit = model.refine(peak, local, steps=4, damping=0.65)
        if peak.strength < minimum:
            continue
        if np.vdot(fit * weights, local).real < 0.7 * peak.strength**2:
            continue
        local -= fit
        peaks.append(peak)


def _refit(model, residual, peaks, damping, minimum):
    """For each peak, fit the data with all other contributions removed."""
    peaks.sort(key=lambda peak: -peak.strength)
    for peak in peaks.copy():
        local = residual[:, peak.window]
        local += model.render(peak)
        fit = model.refine(peak, local, steps=2, damping=damping)
        if peak.strength < minimum:
            peaks.remove(peak)
        else:
            local -= fit


def _refine_detections(model, peaks, residual, min_height, *, keep_all=False):
    """Let overlapping predictions separate before pruning weak contributions."""
    minimum = 0 if keep_all else min_height * np.sqrt(len(residual))
    for damping in (0.50, 0.35, 0.25, 0.18, 0.12, 0.08):
        # CNN heights are approximate. Start with all nonzero signal, then
        # use fitted strengths after the first three sweeps.
        cutoff = minimum if damping < 0.25 else 0.1
        _refit(model, residual, peaks, damping, 0 if keep_all else cutoff)
    return _finish(model, residual, peaks, minimum)


def _residual_sweep(model, peaks, residual, weights, threshold, min_height):
    """Run the same CNN on signal left behind by the joint fit."""
    from .neural import detect

    if not peaks:
        return
    # Subtracting the model on an omitted row leaves the negative prediction.
    # Keep these rows masked on the second pass as well.
    signal = residual.copy()
    signal[model.weights == 0] = 0
    if np.count_nonzero(np.any(signal, axis=1)) < 8:
        return
    remaining = replace(model.spectrum, signal=signal)
    proposals, _ = detect(remaining, model.schedule, weights, threshold)
    model.pool_line_shapes(peaks, residual)
    scale = np.sqrt(len(residual))
    minimum = min_height * scale
    # A typical H line has a spatial L2 norm of about 1.7. Limit detections
    # caused by small shape errors on very bright lines.
    brightest = max(p.strength for p in peaks) / (1.7 * scale)
    cutoff = max(1.0, min_height, 0.06 * brightest)
    count = len(peaks)
    _pursue(model, residual, peaks, cutoff, proposals)
    if len(peaks) > count:
        for peak in peaks[count:]:
            peak.detection_pass = 2
        for _ in range(5):
            _refit(model, residual, peaks, None, minimum)

    if not peaks:
        return
    # Check integrated signal against the observed local residual, which
    # includes unmodelled neighbouring lines as well as receiver noise.
    model.pool_line_shapes(peaks, residual)
    count = len(peaks)
    for peak in peaks.copy():
        noise = max(1, peak.relative_noise * peak.height)
        if peak.strength < 7 * noise:
            residual[:, peak.window] += model.render(peak)
            peaks.remove(peak)
    if len(peaks) < count:
        for _ in range(3):
            _refit(model, residual, peaks, None, minimum)
    peaks.sort(key=lambda p: -p.strength)


def _decompose(model, min_height):
    residual = model.spectrum.signal.copy()
    peaks = []
    seeds = search(model.spectrum, model.schedule, fixed_n=model.fixed_n)
    if not seeds:
        return peaks, residual

    # Start with isolated strong signals. Search the residual twice for
    # weaker peaks obscured by their neighbours or by Fourier side lobes.
    high = seeds[0].height
    threshold = max(min_height, high * 0.09)
    minimum = threshold * np.sqrt(len(residual))
    _pursue(model, residual, peaks, max(1.7, min_height, high * 0.19), seeds)
    for damping in (0.45, 0.30, 0.20):
        _refit(model, residual, peaks, damping, minimum * 1.25)
    _pursue(model, residual, peaks, threshold)
    for damping in (0.30, 0.18, 0.12, 0.10, 0.10):
        _refit(model, residual, peaks, damping, minimum * 1.25)
    _pursue(model, residual, peaks, threshold * 0.65)
    for damping in (0.15, 0.10, 0.07, 0.07):
        _refit(model, residual, peaks, damping, minimum * 1.05)
    return _finish(model, residual, peaks, minimum)


def _finish(model, residual, peaks, minimum):
    if peaks:
        model.pool_line_shapes(peaks, residual)
        for _ in range(10):
            _refit(model, residual, peaks, None, minimum * 1.2)
    peaks.sort(key=lambda peak: -peak.strength)
    return peaks, residual


def _center(peak):
    """Typical coordinates, giving more weight to late indirect phases."""
    return (peak.x0 + peak.x1) / 2, (peak.f0 + 3 * peak.f1) / 4


def _separate(proposals, minimum=0):
    """Defer nearby candidates until the main peak has its own height curve."""
    kept = []
    centers = []
    for seed in proposals:
        if seed.height < minimum:
            break
        x, f = _center(seed)
        if seed.neural_score is None:
            close, ratio = 3.5, 0.85
        else:
            close, ratio = 1.0, 0.60
        confident = seed.neural_score is not None and seed.neural_score >= 0.75
        if not confident and any(
            ((a - x) / 3.8) ** 2 + ((b - f) / 2.3) ** 2 < close
            and seed.height < ratio * h
            for a, b, h in centers
        ):
            continue
        kept.append(seed)
        centers.append((x, f, seed.height))
    return kept


def _curve_seeds(model, min_height):
    """Do the first analytical search before allowing a residual pass."""
    peaks = []
    s = model.spectrum
    residual = s.signal.copy()
    seeds = search(s, model.schedule, fixed_n=model.fixed_n)
    if seeds:
        cutoff = max(1.7, min_height, 0.22 * seeds[0].height)
        _pursue(model, residual, peaks, cutoff, _separate(seeds, cutoff))
        _refine_detections(model, peaks, residual, min_height)
    return peaks, residual


def _companions(model, peaks, residual, weights, threshold, min_height):
    """Resolve close, coherent neighbours before modulation can mask them."""
    from .neural import detect

    signal = residual.copy()
    signal[model.weights == 0] = 0
    if not peaks or np.count_nonzero(np.any(signal, axis=1)) < 8:
        return
    cutoff = max(COMPANION_THRESHOLD, threshold)
    remaining = replace(model.spectrum, signal=signal)
    seeds, _ = detect(remaining, model.schedule, weights, cutoff)
    if not seeds:
        return
    centers = np.array([_center(p) for p in peaks])

    def nearby(seed):
        distance = np.sum(((centers - _center(seed)) / [5, 2.5]) ** 2, axis=1)
        return distance.min() < 1

    additional = []
    high = max(p.strength for p in peaks) / (1.7 * np.sqrt(len(signal)))
    limit = max(1.0, min_height, 0.06 * high)
    _pursue(model, residual, additional, limit, filter(nearby, seeds))
    if additional:
        for peak in additional:
            peak.detection_pass = 2
        peaks.extend(additional)
        minimum = min_height * np.sqrt(len(signal))
        for _ in range(6):
            _refit(model, residual, peaks, None, minimum)
        if peaks:
            model.pool_line_shapes(peaks, residual)


def coarse_detections(model, weights, threshold=CURVE_THRESHOLD, min_height=0.7):
    """The first fit used for both temporal inference and synthetic windows."""
    from .neural import detect, initialize

    proposals, _ = detect(model.spectrum, model.schedule, weights, threshold)
    peaks, residual = initialize(model, _separate(proposals))
    peaks, residual = _refine_detections(model, peaks, residual, min_height)
    _companions(model, peaks, residual, weights, threshold, min_height)
    return peaks, residual


def _flexible_fit(
    model,
    min_height,
    weights,
    threshold,
    trajectory_weights,
    position_points,
    departure_ppm,
    residual_threshold,
    adaptive_departure,
):
    """Resolve motion and amplitude modulation before searching the residual."""
    from .curves import CurveModel
    from .neural import detect

    s = model.spectrum
    first = second = None
    restricted = model.fixed_n or model.schedule.kind == "stationary"
    if restricted:
        # A fixed frequency cannot absorb modulation through an extra shift.
        # Keep the full multi-pass search for these restricted comparators.
        peaks, residual = _decompose(model, min_height)
    elif weights is None:
        peaks, residual = _curve_seeds(model, min_height)
    else:
        first = CURVE_THRESHOLD if threshold is None else threshold
        peaks, residual = coarse_detections(model, weights, first, min_height)

    curves = CurveModel(
        model, trajectory_weights, position_points, departure_ppm, adaptive_departure
    )
    curves.fit(peaks, residual, 8)
    signal = residual.copy()
    signal[model.weights == 0] = 0
    if not restricted and np.count_nonzero(np.any(signal, axis=1)) >= 8:
        if weights is None:
            proposed = search(s, model.schedule, signal, fixed_n=model.fixed_n)
        else:
            second = residual_threshold
            proposed, _ = detect(
                replace(s, signal=signal), model.schedule, weights, second
            )
        high = max((p.strength for p in peaks), default=0) / (
            1.7 * np.sqrt(len(signal))
        )
        cutoff = max(1.0, min_height, 0.04 * high)
        additional = []
        _pursue(model, residual, additional, cutoff, _separate(proposed, cutoff))
        if additional:
            for peak in additional:
                peak.detection_pass = 3 if weights is not None else 2
            peaks.extend(additional)
            curves.fit(peaks, residual, 7)
    curves.finish(peaks, residual, min_height)
    return peaks, residual, first, second


def _fit_fixed_candidates(
    model, peaks, residual, curved, position_points, departure_ppm, adaptive_departure
):
    """Optimize exactly the direct network output, with no new search or pruning."""
    if curved:
        from .curves import CurveModel

        # direct_curves already computed the proposals on the original signal.
        # Passing no network keeps their position and height priors unchanged.
        curves = CurveModel(
            model,
            position_points=position_points,
            departure_ppm=departure_ppm,
            adaptive_departure=adaptive_departure,
        )
        curves.fit(peaks, residual, 8)
        curves.save_traces(peaks, residual)
    else:
        # The solver sorts its working list by strength. Keep the public IDs in
        # detector order so the same starting assignments can also be replayed.
        _refine_detections(model, peaks.copy(), residual, 0, keep_all=True)


def _traces(model, peaks):
    """Expose the fitted endpoints as well as every intermediate position."""
    s = model.spectrum
    hot = _hot_index(model.schedule.fraction)
    paths = np.empty((len(peaks), len(s.signal), 2))
    for path, peak in zip(paths, peaks, strict=True):
        x, f = peak.trace.x, peak.trace.f
        peak.params[:4] = x[0], x[hot], f[0], f[hot]
        path[:, 0] = s.proton(x)
        path[:, 1] = s.nitrogen(f)
    return paths, [p.trace.height for p in peaks]


def estimate(
    spectrum,
    kind="linear",
    *,
    fraction=None,
    min_height=None,
    auto_phase=True,
    fixed_n=False,
    weights=None,
    neural_only=False,
    score_threshold=None,
    flexible=False,
    trajectory_weights=None,
    constant_amplitude=False,
    fixed_candidates=False,
    position_points=None,
    departure_ppm=None,
    residual_threshold=None,
    adaptive_departure=False,
    line_correction=None,
):
    """Estimate tracks from one FT1. Entirely zero rows are treated as missing.

    With weights, a CNN predicts both endpoints of every peak. By default
    these are then refined against the original complex signal.
    Set flexible=True to fit per-peak position and height curves through time.
    With trajectory_weights, a second network predicts intermediate positions
    and heights. It initializes this fit unless neural_only is requested.
    With constant_amplitude=True, fit one height per peak at all increments.
    fixed_candidates applies the joint solver to the direct neural proposals
    with their original IDs. position_points sets the cubic basis size per axis.
    Optional departure_ppm sets H and N scales for departures from a straight
    line in temperature. A zero scale disables this penalty on the given axis.
    residual_threshold can override only the final search on the residual.
    line_correction sets the prior scale of a post-fit profile adjustment.
    """
    # Keep the requested settings for masked refits. With no override, each
    # detector and each pass must select its own default thresholds.
    if neural_only and flexible:
        raise ValueError("Flexible curves require signal refinement")
    if neural_only and constant_amplitude:
        raise ValueError("A constant amplitude constraint requires signal refinement")
    if trajectory_weights is not None and not neural_only:
        flexible = True
    if fixed_candidates and (
        weights is None
        or neural_only
        or constant_amplitude
        or min_height is not None
        or (flexible and trajectory_weights is None)
    ):
        raise ValueError(
            "Fixed candidates require direct neural proposals and variable height"
        )
    if departure_ppm is not None and not flexible:
        raise ValueError("Departure scales require a fitted curved trajectory")
    if adaptive_departure and departure_ppm is None:
        raise ValueError("Adaptive regularization requires departure scales")
    if line_correction is not None:
        if not flexible:
            raise ValueError("Line correction requires fitted curved trajectories")
        if not 0 < line_correction < np.inf:
            raise ValueError("The line correction scale must be finite and positive")
    if residual_threshold is not None:
        if weights is None or neural_only or fixed_candidates:
            raise ValueError(
                "A residual score threshold requires a neural residual search"
            )
        if not 0 < residual_threshold < 1:
            raise ValueError(
                "The residual score threshold must be between zero and one"
            )
    if position_points is not None:
        if not flexible:
            raise ValueError(
                "Position control points require a fitted curved trajectory"
            )
        from .curves import position_count

        position_count(len(spectrum.signal), position_points)
    fit_options = dict(
        min_height=min_height,
        auto_phase=auto_phase,
        fixed_n=fixed_n,
        weights=weights,
        neural_only=neural_only,
        score_threshold=score_threshold,
        flexible=flexible,
        trajectory_weights=trajectory_weights,
        constant_amplitude=constant_amplitude,
        fixed_candidates=fixed_candidates,
        position_points=position_points,
        departure_ppm=departure_ppm,
        residual_threshold=residual_threshold,
        adaptive_departure=adaptive_departure,
        line_correction=line_correction,
    )
    if min_height is None:
        min_height = 0.7 if weights is not None else 1.3
    if min_height <= 0 or not np.isfinite(min_height):
        raise ValueError("The height threshold must be positive and finite")
    if weights is None and (
        neural_only or score_threshold is not None or trajectory_weights is not None
    ):
        raise ValueError("Neural options require --weights")
    if weights is not None and (fixed_n or kind == "stationary"):
        raise ValueError("The neural detector requires a moving two-axis model")
    schedule = infer_schedule(spectrum.signal, kind, fraction)
    calibration = calibrate(spectrum.signal) if auto_phase else Calibration()
    corrected = replace(spectrum, signal=calibration.apply(spectrum.signal))
    model = Model(
        corrected, schedule, fixed_n=fixed_n, constant_amplitude=constant_amplitude
    )
    method = "physics"
    cutoff = residual_threshold
    if cutoff is None:
        cutoff = score_threshold if score_threshold is not None else 0.15
    residual_threshold = None
    paths = None
    if flexible and not fixed_candidates:
        method = "neural_flexible" if weights is not None else "physics_flexible"
        if trajectory_weights is not None:
            method = "temporal_refined"
        peaks, residual, score_threshold, residual_threshold = _flexible_fit(
            model,
            min_height,
            weights,
            score_threshold,
            trajectory_weights,
            position_points,
            departure_ppm,
            cutoff,
            adaptive_departure,
        )
    elif weights is None:
        peaks, residual = _decompose(model, min_height)
    else:
        from .neural import detect, direct_curves, initialize

        if trajectory_weights is not None and score_threshold is None:
            score_threshold = CURVE_THRESHOLD
        proposals, initial_threshold = detect(
            corrected, schedule, weights, score_threshold
        )
        if trajectory_weights is not None:
            proposals = _separate(proposals)
        peaks, residual = initialize(model, proposals)
        if trajectory_weights is not None:
            method = "temporal"
            residual = direct_curves(model, peaks, trajectory_weights)
        elif neural_only or fixed_candidates:
            method = "neural"
            if peaks:
                model.pool_line_shapes(peaks, residual)
        else:
            method = "neural_refined"
            peaks, residual = _refine_detections(model, peaks, residual, min_height)
            residual_threshold = cutoff
            _residual_sweep(
                model, peaks, residual, weights, residual_threshold, min_height
            )
        if fixed_candidates:
            _fit_fixed_candidates(
                model,
                peaks,
                residual,
                trajectory_weights is not None,
                position_points,
                departure_ppm,
                adaptive_departure,
            )
            method += "_fixed"
        score_threshold = initial_threshold
    if flexible or trajectory_weights is not None:
        paths, amplitudes = _traces(model, peaks)
    else:
        amplitudes = [model.basis @ peak.coefficients for peak in peaks]
    result = Result(
        corrected,
        schedule,
        calibration,
        peaks,
        corrected.signal - residual,
        amplitudes,
        method,
        score_threshold,
        residual_threshold,
        fit_options,
        paths,
    )
    if line_correction is not None:
        from .profiles import refine

        refine(result, line_correction)
    return result
