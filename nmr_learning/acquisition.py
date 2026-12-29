"""Draw nonstationary HSQC populations from the protocol's immutable snapshot."""

from dataclasses import dataclass, field

import numpy as np

from .calibration import (
    COLUMNS,
    MAX_RATE_H,
    Calibration,
    common_trend,
    default_calibration,
)

__all__ = [
    "COLUMNS",
    "MAX_RATE_H",
    "PROTEINS",
    "PROFILES",
    "Population",
    "Protocol",
    "draw",
    "heating",
    "protocol",
]

PROTEINS = ("GB3", "PDZ", "GB1")
PROFILES = ("linear", "exponential", "cycle", "control")


def __getattr__(name):
    # Compatibility for callers inspecting the original bundled populations.
    if name == "ENSEMBLES":
        return default_calibration().protein
    raise AttributeError(name)


@dataclass(frozen=True)
class Protocol:
    protein: str
    profile: str
    pairs: int
    start_c: float
    hot_c: float
    mode: str
    slow: bool = False
    pair_seconds: float | None = None
    calibration: Calibration = field(default_factory=default_calibration, repr=False)

    def __post_init__(self):
        if self.protein not in PROTEINS or self.profile not in PROFILES:
            raise ValueError("Unknown protein or heating profile")
        if self.pairs not in (64, 128):
            raise ValueError("Use 64 or 128 quadrature pairs")
        modes = ("rance-kay",) if self.protein == "GB1" else ("states", "echo")
        if self.mode not in modes:
            raise ValueError(f"{self.protein} requires one of {modes}")
        if not 25 <= self.start_c <= self.hot_c <= 50:
            raise ValueError("Expected 25 <= start <= hot <= 50 degrees Celsius")
        if (self.profile == "control") != (self.start_c == self.hot_c):
            raise ValueError("Only a control has equal start and hot temperatures")
        if self.slow and (self.profile != "linear" or self.protein != "GB3"):
            raise ValueError("The slow ramp is a linear GB3 protocol")
        if self.pair_seconds is not None and not 0 < self.pair_seconds < np.inf:
            raise ValueError("Invalid pair duration")

    @property
    def group(self):
        return self.calibration.protein[self.protein]

    @property
    def instrument(self):
        return getattr(self.calibration.instrument, self.group.instrument)

    @property
    def acquisition(self):
        return getattr(self.calibration.mode, self.mode.replace("-", "_"))

    @property
    def full_echo(self):
        return self.mode == "echo" and self.profile in ("exponential", "cycle")

    @property
    def processing(self):
        if self.full_echo:
            return self.calibration.mode.echo_full
        return self.acquisition

    @property
    def h_mhz(self):
        return self.instrument.h_mhz

    @property
    def n_mhz(self):
        return self.instrument.n_mhz

    @property
    def h_sw(self):
        return self.instrument.h_sw_hz

    @property
    def h_carrier(self):
        return self.instrument.h_carrier_ppm

    @property
    def n_sw(self):
        return self.acquisition.n_sw_hz

    @property
    def n_carrier(self):
        return self.acquisition.n_carrier_ppm

    @property
    def direct_points(self):
        return self.acquisition.direct_points

    @property
    def first_point(self):
        return self.processing.first_point

    @property
    def baseline_points(self):
        return self.processing.baseline_points

    @property
    def h_step(self):
        return self.h_sw / self.h_mhz / COLUMNS

    @property
    def h_left(self):
        return self.h_carrier + self.h_step * (COLUMNS // 2)

    @property
    def n_step(self):
        return self.n_sw / self.n_mhz / self.pairs

    @property
    def delay(self):
        return self.acquisition.delay

    @property
    def t1(self):
        return (np.arange(self.pairs) + self.delay) / self.n_sw

    @property
    def seconds(self):
        # Nominal interval excluding dummy scans. Supply a measured value
        # when available, particularly for externally controlled ramps.
        interval = self.pair_seconds or self.instrument.pair_seconds
        return np.arange(self.pairs) * interval

    @property
    def fast_ramp(self):
        return self.profile == "linear" and self.mode == "echo" and not self.slow


def protocol(
    protein="GB3",
    profile="exponential",
    pairs=64,
    *,
    start_c=25.0,
    hot_c=None,
    mode=None,
    slow=False,
    pair_seconds=None,
    calibration=None,
):
    """Choose catalog defaults while allowing controlled counterfactuals."""
    if hot_c is None:
        if profile == "control":
            hot_c = start_c
        else:
            hot_c = start_c + (
                5 if protein == "GB1" or profile == "exponential" else 12.7
            )
    if mode is None:
        if protein == "GB1":
            mode = "rance-kay"
        elif profile in ("linear", "cycle") or (profile != "control" and hot_c == 37.7):
            mode = "echo"
        else:
            mode = "states"
    return Protocol(
        protein,
        profile,
        pairs,
        start_c,
        hot_c,
        mode,
        slow,
        pair_seconds,
        calibration or default_calibration(),
    )


def heating(p, rng):
    """Return achieved motion fraction and sample temperature at each pair."""
    # Consume the same number of draws for every protocol. A fixed seed
    # then gives the same underlying residues in a ramp and its controls.
    speed, shape, delay, turn, start = rng.normal(size=5)
    if p.profile == "control":
        return np.zeros(p.pairs), np.full(p.pairs, p.start_c)
    span = p.hot_c - p.start_c
    if p.profile == "linear":
        fraction = np.linspace(0, 1, p.pairs)
        return fraction, p.start_c + span * fraction

    # Methanol constrains the response time. Lag, stretching and initial
    # equilibration are approximate, inferred from collective proton motion.
    inst = p.instrument
    thermal = p.calibration.thermal
    rate = np.interp(p.start_c, inst.start_c, inst.rates_per_s)
    tau = inst.tau_factor / rate * np.exp(thermal.log_sd * speed)
    power = np.clip(inst.power + thermal.power_sd * shape, *thermal.power_limits)
    lag = max(0, inst.lag_s + inst.lag_s_per_k * span + thermal.lag_sd_s * delay)
    seconds = p.seconds
    age = np.maximum(0, seconds - lag) / tau
    rise = -np.expm1(-(age**power))
    if p.profile == "cycle":
        turn = seconds[-1] / 2 + thermal.turn_offset_s + thermal.turn_sd_s * turn
        cooling = np.maximum(0, seconds - turn) / (thermal.cooling_factor * tau)
        rise *= np.exp(-(cooling**thermal.cooling_power))
    if rise.max() == 0:
        raise ValueError("No heating during this acquisition. Check pair duration")
    initial = np.clip(
        inst.initial_fraction + inst.initial_sd * start, 0, thermal.max_initial
    )
    temperature = p.start_c + span * (initial + (1 - initial) * rise)
    return rise / rise.max(), temperature


@dataclass(frozen=True)
class Population:
    protocol: Protocol
    fraction: np.ndarray
    temperature: np.ndarray
    named: np.ndarray  # subset for deliberately incomplete Sparky lists
    path: np.ndarray  # peak, increment, (H, N) in ppm
    height: np.ndarray  # absorptive line center, before noise
    rate_h: np.ndarray  # effective direct decay in inverse seconds
    rate_n: np.ndarray  # effective indirect decay in inverse seconds
    coupling: np.ndarray  # effective doublet separation in Hz
    phase: np.ndarray  # residual indirect phase in radians
    dispersion: np.ndarray  # coefficient of the direct dispersion line

    @property
    def x(self):
        return (self.protocol.h_left - self.path[..., 0]) / self.protocol.h_step

    @property
    def f(self):
        return (self.path[..., 1] - self.protocol.n_carrier) / self.protocol.n_step


def _positions(p, group, rng, fraction, temperature, trajectory):
    """Joint starting positions, correlated slopes, and small smooth bends."""
    g = p.calibration.geometry
    count = group.count
    z = rng.normal(size=(count, 2))
    # Taper the dense amide region before adding distinct outlying groups.
    z[:, 0] = g.h_taper[0] * np.tanh(z[:, 0] / g.h_taper[1])
    z[:, 1] = g.n_mix[0] * z[:, 0] + g.n_mix[1] * z[:, 1]
    points = group.center + z * group.spread
    # Distinct low-N and downfield groups in the stable peak lists.
    low = slice(1, group.low_n + 1)
    points[low] = rng.normal(g.low_center, g.low_sd, (group.low_n, 2))
    points[0] = rng.normal(g.first_center, g.first_sd)
    if p.protein == "GB1":
        points[group.named - 1] = points[0] + rng.normal(g.gb1_offset, g.gb1_offset_sd)
    if p.protein == "PDZ":
        cluster = slice(group.named - g.pdz_cluster_size, group.named)
        points[cluster] = rng.normal(g.pdz_center, g.pdz_sd, (g.pdz_cluster_size, 2))
    bounds = np.array([g.h_limits, g.n_limits])
    points = np.clip(points, bounds[:, 0], bounds[:, 1])
    # Side-chain-like pairs are deliberately absent from the lists.
    side = slice(group.named, group.named + 2 * group.side_pairs)
    h_sd, separation_sd, n_sd = group.side_sd_ppm
    h = rng.normal(g.side_mean[0], h_sd, group.side_pairs)
    if len(h):
        h[0] += group.first_side_shift_ppm
    separation = rng.normal(g.side_mean[1], separation_sd, len(h))
    points[side, 0] = np.column_stack((h, h + separation)).ravel()
    nitrogen = rng.normal(g.side_mean[2], n_sd, len(h))
    points[side, 1] = np.repeat(nitrogen, 2)

    residue = rng.normal(size=(count, 2))
    rho = group.slope_rho
    residue[:, 1] = rho * residue[:, 0] + np.sqrt(1 - rho**2) * residue[:, 1]
    z = (points - group.center) / group.spread
    centered = (
        g.slope_weight * residue
        - np.clip(z, -g.position_limit, g.position_limit) * g.position_weight
    )
    slopes = group.slope + rng.normal(0, g.scan_slope_sd) + centered * group.slope_sd
    if p.protein != "GB1":
        # Strong unlisted low-N pairs have smaller H slopes than the amides.
        side_n = g.pdz_side_n_slope if p.protein == "PDZ" else g.gb3_side_n_slope
        slopes[side] = [g.side_h_slope, side_n] + residue[side] * g.side_slope_sd
    slopes[side, 1] = np.repeat(slopes[side, 1][::2], 2)
    residual = rng.normal(size=(count, 2))
    if p.protein != "GB3":
        # The spread of the N departures includes a long tail.
        residual[:, 1] = rng.standard_t(g.bend_df, count).clip(
            -g.bend_limit, g.bend_limit
        )
    residual[side, 1] = np.repeat(residual[side, 1][::2], 2)
    # Parameterize by temperature so controls and moving spectra agree
    # even at intermediate temperatures. Soften extrapolation past the chord.
    trend = common_trend(group)
    common = trend(temperature.clip(max=trend.x[-1]))
    t = (temperature - 25)[:, None]
    u = t / group.bend_span_k
    bend = 4 * u * (1 - u) / (1 + np.maximum(0, u - 1))
    offset = (
        common + t * slopes[:, None] + bend * (residual * group.bend_scale)[:, None]
    )
    if trajectory == "linear":
        hot = offset[:, fraction.argmax()]
        offset = offset[:, :1] + fraction[:, None] * (hot - offset[:, 0])[:, None]
    path = points[:, None] + 1e-3 * offset
    return path, side


def _relaxation(p, rng, temperature, count, side):
    """Share a broadening component between both axes and loss of intensity."""
    r = p.calibration.relaxation
    t = temperature - 25
    if p.protein == "GB1":
        h = r.gb1_h[0] + r.gb1_h[1] * np.exp(-t / r.gb1_h[2])
        n = r.gb1_n[0] + r.gb1_n[1] * np.exp(-t / r.gb1_n[2])
        slope, extra, threshold = r.gb1_loss
        loss = slope * t + extra * np.maximum(0, t - threshold)
    elif p.protein == "GB3":
        h = r.gb3_h[0] + r.gb3_h[1] * t + r.gb3_h[2] * t**2
        n = r.gb3_n[0] + r.gb3_n[1] * t
        loss = r.gb3_loss[0] * t + r.gb3_loss[1] * t**2
        if p.mode == "echo":
            intercept, slope = r.gb3_slow_h if p.slow else r.gb3_echo_h
            h = intercept + slope * t
            n *= r.gb3_linear_n_factor if p.profile == "linear" else r.gb3_echo_n_factor
            loss *= r.gb3_fast_loss_factor if p.fast_ramp else r.gb3_echo_loss_factor
    else:
        h = r.pdz_h[0] + r.pdz_h[1] * t
        n = r.pdz_n[0] + r.pdz_n[1] * t
        slope, extra, threshold = r.pdz_loss
        loss = slope * t + extra * np.maximum(0, t - threshold)
        if p.fast_ramp:
            loss += r.pdz_fast_loss_per_k * t
    broad = rng.normal(size=(count, 1))
    tail = rng.exponential(size=(count, 1)) * (
        rng.random((count, 1)) < r.tail_probability
    )

    def effective(base, axis, limits):
        rates = base * np.exp(
            r.broad_log_scale[axis] * broad
            + rng.normal(0, r.independent_log_sd[axis], (count, 1))
            + r.tail_scale[axis] * tail
        )
        rates[side] *= r.side_factor
        return rates.clip(*limits)

    return effective(h, 0, r.h_limits), effective(n, 1, r.n_limits), loss, broad, tail


def _heights(p, group, rng, temperature, coupling, side, rates, amplitude, bright_loss):
    _, rate_n, loss, broad, tail = rates
    count = len(coupling)
    h = p.calibration.height
    gain = 1.0
    if p.mode == "echo":
        if p.protein == "PDZ":
            gain = h.pdz_fast_gain if p.fast_ramp else h.pdz_echo_gain
        elif p.fast_ramp:
            gain = h.gb3_fast_gain
        else:
            gain = h.gb3_slow_gain if p.slow else h.gb3_echo_gain
    brightness = rng.normal(0, h.brightness_sd, (count, 1))
    brightness -= broad * group.broad_penalty
    brightness -= (coupling[:, None] - h.coupling_pivot_hz) * group.coupling_penalty
    strength = group.intensity * gain * np.exp(brightness - h.tail_penalty * tail)
    if p.protein == "PDZ":
        first = group.named - p.calibration.geometry.pdz_cluster_size
        strength[first : group.named] *= (
            h.pdz_states_cluster if p.mode == "states" else h.pdz_echo_cluster
        )
    elif p.protein == "GB1":
        strength[0] *= h.gb1_first_gain
    strength[side] *= group.echo_side_gain if p.mode == "echo" else group.side_gain
    weak = group.extra - group.strong_extra
    if weak:
        strength[-weak:] *= rng.uniform(h.weak_lower, group.weak_upper, (weak, 1))
    strength *= np.exp(rng.normal(0, h.scan_sd))
    slope = rng.normal(0, h.slope_sd_per_k, (count, 1)) - h.tail_loss_per_k * tail
    slope[side] -= h.side_loss_per_k
    intrinsic = np.exp(slope * (temperature - 25) - loss)
    # Retain uncommon gains and dips as perturbations, without assuming
    # that an intensity change identifies a particular exchange mechanism.
    if p.profile != "control":
        t = np.linspace(0, 1, p.pairs)
        event = rng.random((count, 1))
        growth = rng.uniform(*h.growth, (count, 1)) * (t - 0.5)
        center = rng.uniform(*h.dip_center, (count, 1))
        dip = -rng.uniform(*h.dip_depth, (count, 1)) * np.exp(
            -0.5 * ((t - center) / h.dip_width) ** 2
        )
        growth_end = h.growth_probability
        dip_end = growth_end + h.dip_probability
        intrinsic *= np.exp(
            np.where(event < growth_end, growth, np.where(event < dip_end, dip, 0))
        )
    receiver = np.exp(rng.normal(0, h.receiver_sd, p.pairs))
    if p.profile == "linear":
        first_range = h.gb3_linear_first if p.protein == "GB3" else h.other_linear_first
    else:
        first_range = h.gb3_first if p.protein == "GB3" else h.other_first
    receiver[0] *= rng.uniform(*first_range)
    jitter = np.exp(rng.normal(0, h.jitter_sd, (count, p.pairs)))
    initial = strength * intrinsic[:, :1]
    signal = strength * intrinsic * receiver * jitter
    if bright_loss:
        # A minority of strong peaks lose more energy than the median
        # assigned peak, most visibly in warm GB1. This is an empirical
        # association with simulated brightness, not a microscopic rate.
        level = (signal * np.exp(-rate_n * p.t1)).mean(1, keepdims=True)
        relative = level / np.median(level[: group.named])
        bright = np.clip((relative - h.bright_start) / h.bright_width, 0, 1)
        warm = (
            np.clip((p.hot_c - h.gb1_warm_start_c) / h.gb1_warm_span_k, 0, 1)
            if p.protein == "GB1"
            else 0
        )
        extra = (
            h.bright_rate_per_s + h.warm_rate_per_s * warm
        ) * bright + h.rate_offset_per_s
        rate_n = rate_n + extra
        # Pivot the adjustment near the first quarter to preserve early SNR.
        gain = np.exp(extra * (h.pivot_fraction * p.t1.mean()))
        signal *= gain
        initial *= gain
    attenuation = np.exp(-rate_n * p.t1)
    height = signal * attenuation
    if amplitude == "constant":
        height = np.broadcast_to(height.mean(1, keepdims=True), height.shape).copy()
    elif amplitude == "intrinsic":
        height = initial * attenuation
    return height, rate_n


def draw(p, rng, *, trajectory="curved", amplitude="variable", bright_loss=True):
    """Sample ground truth independently of rendering, receiver noise and gaps."""
    if trajectory not in ("linear", "curved"):
        raise ValueError(f"Unknown trajectory model {trajectory}")
    if amplitude not in ("variable", "constant", "intrinsic"):
        raise ValueError(f"Unknown amplitude model {amplitude}")
    group = p.group
    fraction, temperature = heating(p, rng)
    path, side = _positions(p, group, rng, fraction, temperature, trajectory)
    count = len(path)
    rates = _relaxation(p, rng, temperature, count, side)
    j = p.calibration.coupling
    centers = np.where(rng.random(count) < j.low_probability, *j.means_hz)
    coupling = rng.normal(centers, j.sd_hz)
    coupling[side] = rng.uniform(*j.side_hz, 2 * group.side_pairs)
    coupling = coupling.clip(*j.limits_hz)
    height, rate_n = _heights(
        p, group, rng, temperature, coupling, side, rates, amplitude, bright_loss
    )
    receiver = p.calibration.receiver
    phase = rng.normal(0, receiver.phase_scan_sd) + rng.normal(
        0, receiver.phase_peak_sd, count
    )
    dispersion = rng.normal(0, receiver.dispersion_sd, count)
    if p.mode == "echo":
        offset = path[:, 0, 0] - receiver.pivot_ppm
        dispersion += receiver.echo_dispersion_slope * offset
        if p.fast_ramp:
            phase += receiver.fast_phase_slope * offset
    named = np.arange(count) < group.named
    return Population(
        p,
        fraction,
        temperature,
        named,
        path,
        height,
        rates[0],
        rate_n,
        coupling,
        phase,
        dispersion,
    )
