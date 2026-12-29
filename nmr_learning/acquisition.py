"""Synthetic nonstationary HSQC populations in the experimental reference frames.

The constants are rounded population summaries and modelling choices for these
collections. No peak coordinates, traces, or measured spectra are required.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

PROTEINS = ("GB3", "PDZ", "GB1")
PROFILES = ("linear", "exponential", "cycle", "control")
COLUMNS = 2048
MAX_RATE_H = 140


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
    def h_mhz(self):
        return 599.833 if self.protein == "GB1" else 600.633

    @property
    def n_mhz(self):
        return 60.787 if self.protein == "GB1" else 60.868

    @property
    def h_sw(self):
        return 12019.231 if self.protein == "GB1" else 9615.385

    @property
    def n_sw(self):
        return {"states": 2191.060, "echo": 2130.379, "rance-kay": 2100.0}[self.mode]

    @property
    def n_carrier(self):
        return {"states": 117.075, "echo": 117.079, "rance-kay": 117.897}[self.mode]

    @property
    def direct_points(self):
        # FDF2TDSIZE after digital filter correction, before zero filling.
        return {"states": 955, "echo": 946, "rance-kay": 1024}[self.mode]

    @property
    def first_point(self):
        # Five echo series retain the full first sample in the direct window.
        return (
            1.0
            if self.mode == "echo" and self.profile in ("exponential", "cycle")
            else 0.5
        )

    @property
    def baseline_points(self):
        # These same scripts run CBF after phasing. On the 2048-point
        # grid its default tail is the last 206 samples, including both ends.
        return 206 if self.first_point == 1 else 0

    @property
    def h_step(self):
        return self.h_sw / self.h_mhz / COLUMNS

    @property
    def h_left(self):
        return 4.773 + self.h_step * (COLUMNS // 2)

    @property
    def n_step(self):
        return self.n_sw / self.n_mhz / self.pairs

    @property
    def delay(self):
        return 0.5 if self.mode == "states" else 0.0

    @property
    def t1(self):
        return (np.arange(self.pairs) + self.delay) / self.n_sw

    @property
    def seconds(self):
        # Nominal interval excluding dummy scans. Supply a measured value
        # when available, particularly for externally controlled ramps.
        interval = self.pair_seconds or (5.36 if self.protein == "GB1" else 4.65)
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
    return Protocol(protein, profile, pairs, start_c, hot_c, mode, slow, pair_seconds)


# Post-dummy methanol rates (s^-1), in order of increasing starting temperature.
BRUKER_RATES = (0.0231, 0.0236, 0.0216, 0.0206)
VARIAN_RATES = (0.0121, 0.0119, 0.0119, 0.0120, 0.0117)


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
    varian = p.protein == "GB1"
    rates = VARIAN_RATES if varian else BRUKER_RATES
    rate = np.interp(p.start_c, 25 + 5 * np.arange(len(rates)), rates)
    tau = (0.96 if varian else 1.15) / rate * np.exp(0.045 * speed)
    power = np.clip((1.13 if varian else 1.37) + 0.08 * shape, 0.85, 1.7)
    lag = max(0, (3.0 if varian else 0.68 * span) + 2 * delay)
    seconds = p.seconds
    age = np.maximum(0, seconds - lag) / tau
    rise = -np.expm1(-(age**power))
    if p.profile == "cycle":
        turn = seconds[-1] / 2 + 22 + 3 * turn
        cooling = np.maximum(0, seconds - turn) / (1.1 * tau)
        rise *= np.exp(-(cooling**1.5))
    if rise.max() == 0:
        raise ValueError("No heating during this acquisition. Check pair duration")
    initial = np.clip(0.23 + 0.035 * start, 0, 0.4) if varian else 0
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


@dataclass(frozen=True)
class Ensemble:
    named: int
    low_n: int  # named peaks in the low-nitrogen cluster
    side_pairs: int  # pairs of distinct lines sharing an indirect frequency
    extra: int  # additional unassigned lines, including weak peaks
    center: tuple
    spread: tuple
    slope: tuple  # apparent ppb/K, including the reference frame
    slope_sd: tuple
    bend_scale: tuple
    intensity: float  # typical line-center height at 25 °C in noise units


ENSEMBLES = {
    "GB3": Ensemble(
        named=54,
        low_n=6,
        side_pairs=5,
        extra=41,
        center=(8.39, 121.3),
        spread=(0.61, 4.5),
        slope=(6.7, 5.7),
        slope_sd=(2.5, 10.1),
        bend_scale=(1.7, 9.0),
        intensity=94,
    ),
    "PDZ": Ensemble(
        named=82,
        low_n=10,
        side_pairs=7,
        extra=35,
        center=(8.49, 120.6),
        spread=(0.56, 4.3),
        slope=(6.0, 1.7),
        slope_sd=(3.3, 15.2),
        bend_scale=(1.5, 7.0),
        intensity=28,
    ),
    "GB1": Ensemble(
        named=56,
        low_n=6,
        side_pairs=3,
        extra=14,
        center=(8.38, 121.2),
        spread=(0.65, 4.5),
        slope=(7.35, 4.8),
        slope_sd=(2.2, 11.6),
        bend_scale=(1.35, 15.5),
        intensity=33,
    ),
}

# Apparent common departures in ppb from chords anchored at 25 and
# 37.7 C (40 C for GB1). Preserve the experimental reference frame.
# Shrink departures outside that interval, where extrapolating the chord
# amplifies list and referencing errors.
COMMON = {
    "GB3": PchipInterpolator(
        [25, 30, 35, 37.7, 40, 45],
        [[0, 0], [2.8, -7.5], [4.8, -15], [0, 0], [3, -12], [4, -17]],
    ),
    "PDZ": PchipInterpolator(
        [25, 30, 35, 37.7], [[0, 0], [0.8, -1.7], [0.5, -3], [0, 0]]
    ),
    "GB1": PchipInterpolator(
        [25, 30, 35, 40, 45, 50],
        [[0, 0], [1, 1], [0.3, 0], [0, 0], [1, -1], [-1, -2]],
    ),
}


def _positions(p, group, rng, fraction, temperature, trajectory):
    """Joint starting positions, correlated slopes, and small smooth bends."""
    count = group.named + 2 * group.side_pairs + group.extra
    z = rng.normal(size=(count, 2))
    # Taper the dense amide region before adding distinct outlying groups.
    z[:, 0] = 2.2 * np.tanh(z[:, 0] / 1.86)
    z[:, 1] = 0.23 * z[:, 0] + 0.973 * z[:, 1]
    points = group.center + z * group.spread
    # Distinct low-N and downfield groups in the stable peak lists.
    low = slice(1, group.low_n + 1)
    points[low] = rng.normal([8.05, 108], [0.57, 2.45], (group.low_n, 2))
    points[0] = rng.normal([10.42, 130.3], [0.12, 1.0])
    if p.protein == "GB1":
        points[group.named - 1] = points[0] + rng.normal([-0.16, 0], [0.1, 0.5])
    if p.protein == "PDZ":
        points[group.named - 6 : group.named] = rng.normal(
            [8.3, 120.4], [0.11, 1.3], (6, 2)
        )
    points = np.clip(points, [6.25, 102], [10.6, 132.9])
    # Side-chain-like pairs are deliberately absent from the lists.
    side = slice(group.named, group.named + 2 * group.side_pairs)
    clustered = p.protein == "PDZ"
    h = rng.normal(6.91, 0.066 if clustered else 0.14, group.side_pairs)
    if p.protein == "GB3":
        h[0] -= 0.44
    separation = rng.normal(0.67, 0.07 if clustered else 0.14, len(h))
    points[side, 0] = np.column_stack((h, h + separation)).ravel()
    nitrogen = rng.normal(112.6, 0.38 if clustered else 1.5, len(h))
    points[side, 1] = np.repeat(nitrogen, 2)

    residue = rng.normal(size=(count, 2))
    rho = 0.23 if clustered else 0.31
    residue[:, 1] = rho * residue[:, 0] + np.sqrt(1 - rho**2) * residue[:, 1]
    z = (points - group.center) / group.spread
    centered = 0.92 * residue - np.clip(z, -2, 2) * [0.40, 0.25]
    slopes = group.slope + rng.normal(0, [0.3, 1.1]) + centered * group.slope_sd
    if p.protein != "GB1":
        # Strong unlisted low-N pairs have smaller H slopes than the amides.
        slopes[side] = [4.6, -17 if clustered else -13] + residue[side] * [1.6, 9.0]
    slopes[side, 1] = np.repeat(slopes[side, 1][::2], 2)
    residual = rng.normal(size=(count, 2))
    if p.protein != "GB3":
        # The spread of the N departures includes a long tail.
        residual[:, 1] = rng.standard_t(3, count).clip(-5, 5)
    residual[side, 1] = np.repeat(residual[side, 1][::2], 2)
    # Parameterize by temperature so controls and moving spectra agree
    # even at intermediate temperatures. Soften extrapolation past the chord.
    trend = COMMON[p.protein]
    common = trend(temperature.clip(max=trend.x[-1]))
    t = (temperature - 25)[:, None]
    u = t / (15 if p.protein == "GB1" else 12.7)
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
    t = temperature - 25
    if p.protein == "GB1":
        h = 12 + 3.5 * np.exp(-t / 8)
        n = 3.4 + 4 * np.exp(-t / 6)
        loss = 0.018 * t + 0.045 * np.maximum(0, t - 12)
    elif p.protein == "GB3":
        h = 34 + 0.85 * t + 0.014 * t**2
        n = 15.6 + 0.12 * t
        loss = 0.021 * t + 0.00065 * t**2
        if p.mode == "echo":
            h = 38 + 0.45 * t
            if p.slow:
                h = 36 - 0.15 * t
            n = n * (0.49 if p.profile == "linear" else 0.71)
            loss *= 0.45 if p.fast_ramp else 0.75
    else:
        h = 40 - 0.5 * t
        n = 17.1 - 0.15 * t
        loss = 0.008 * t + 0.065 * np.maximum(0, t - 10)
        if p.fast_ramp:
            loss += 0.021 * t
    broad = rng.normal(size=(count, 1))
    tail = rng.exponential(size=(count, 1)) * (rng.random((count, 1)) < 0.28)
    rate_h = h * np.exp(0.18 * broad + rng.normal(0, 0.11, (count, 1)) + 0.15 * tail)
    rate_n = n * np.exp(0.16 * broad + rng.normal(0, 0.12, (count, 1)) + 0.6 * tail)
    rate_h[side] *= 0.65
    rate_n[side] *= 0.65
    return rate_h.clip(5, MAX_RATE_H), rate_n.clip(1, 85), loss, broad, tail


def _heights(p, group, rng, temperature, coupling, side, rates, amplitude, bright_loss):
    _, rate_n, loss, broad, tail = rates
    count = len(coupling)
    gain = 1.0
    if p.mode == "echo":
        gain = 0.83 if not p.slow else 0.94
        if p.protein == "PDZ":
            gain = 0.75
        if p.fast_ramp:
            gain = 0.25 if p.protein == "PDZ" else 0.67
    brightness = rng.normal(0, 0.19, (count, 1))
    brightness -= broad * (0.28 if p.protein == "PDZ" else 0.14)
    brightness -= (coupling[:, None] - 7) * (0.09 if p.protein == "GB1" else 0.035)
    strength = group.intensity * gain * np.exp(brightness - 0.11 * tail)
    if p.protein == "PDZ":
        strength[group.named - 6 : group.named] *= 2.2 if p.mode == "states" else 1.5
    elif p.protein == "GB1":
        strength[0] *= 1.4
    # The unlisted low-N cluster is relatively weaker in the PDZ echo scans
    # than in the States controls. GB1 has very little signal in this region.
    side_gain = 1.6 if p.mode == "echo" else 2.35
    strength[side] *= {"GB3": 1.65, "GB1": 0.12, "PDZ": side_gain}[p.protein]
    additional = {"GB3": 5, "GB1": 0, "PDZ": 10}[p.protein]
    weak = group.extra - additional
    strength[-weak:] *= rng.uniform(
        0.032, 0.18 if p.protein != "PDZ" else 0.28, (weak, 1)
    )
    strength *= np.exp(rng.normal(0, 0.07))
    slope = rng.normal(0, 0.009, (count, 1)) - 0.02 * tail
    slope[side] -= 0.055
    intrinsic = np.exp(slope * (temperature - 25) - loss)
    # Retain uncommon gains and dips as perturbations, without assuming
    # that an intensity change identifies a particular exchange mechanism.
    if p.profile != "control":
        t = np.linspace(0, 1, p.pairs)
        event = rng.random((count, 1))
        growth = rng.uniform(0.6, 1.4, (count, 1)) * (t - 0.5)
        center = rng.uniform(0.2, 0.8, (count, 1))
        dip = -rng.uniform(0.2, 0.8, (count, 1)) * np.exp(
            -0.5 * ((t - center) / 0.12) ** 2
        )
        intrinsic *= np.exp(
            np.where(event < 0.025, growth, np.where(event < 0.05, dip, 0))
        )
    receiver = np.exp(rng.normal(0, 0.012, p.pairs))
    if p.profile == "linear":
        receiver[0] *= (
            rng.uniform(0.92, 1.12) if p.protein == "GB3" else rng.uniform(0.76, 0.9)
        )
    elif p.protein == "GB3":
        receiver[0] *= rng.uniform(1.00, 1.18)
    else:
        receiver[0] *= rng.uniform(0.93, 1.09)
    jitter = np.exp(rng.normal(0, 0.03, (count, p.pairs)))
    initial = strength * intrinsic[:, :1]
    signal = strength * intrinsic * receiver * jitter
    if bright_loss:
        # A minority of strong peaks lose more energy than the median
        # assigned peak, most visibly in warm GB1. This is an empirical
        # association with simulated brightness, not a microscopic rate.
        level = (signal * np.exp(-rate_n * p.t1)).mean(1, keepdims=True)
        relative = level / np.median(level[: group.named])
        bright = np.clip((relative - 1.25) / 0.5, 0, 1)
        warm = np.clip((p.hot_c - 35) / 10, 0, 1) if p.protein == "GB1" else 0
        extra = (3 + 8 * warm) * bright - 0.5
        rate_n = rate_n + extra
        # Pivot the adjustment near the first quarter to preserve early SNR.
        gain = np.exp(extra * (0.5 * p.t1.mean()))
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
    group = ENSEMBLES[p.protein]
    fraction, temperature = heating(p, rng)
    path, side = _positions(p, group, rng, fraction, temperature, trajectory)
    count = len(path)
    rates = _relaxation(p, rng, temperature, count, side)
    coupling = rng.normal(np.where(rng.random(count) < 0.4, 4.7, 8.9), 1.05)
    coupling[side] = rng.uniform(0, 5, 2 * group.side_pairs)
    coupling = coupling.clip(0, 11)
    height, rate_n = _heights(
        p, group, rng, temperature, coupling, side, rates, amplitude, bright_loss
    )
    phase = rng.normal(0, 0.025) + rng.normal(0, 0.05, count)
    dispersion = rng.normal(0, 0.055, count)
    if p.mode == "echo":
        # These scans retain markedly larger frequency-dependent phase errors.
        dispersion += 0.13 * (path[:, 0, 0] - 8.3)
        if p.fast_ramp:
            phase += 0.12 * (path[:, 0, 0] - 8.3)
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
