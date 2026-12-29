"""Validated, immutable simulation settings. The snapshot contains data only."""

import hashlib
import math
import re
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import get_args, get_origin

from scipy.interpolate import PchipInterpolator

COLUMNS = 2048
MAX_RATE_H = 140
DEFAULT_FILE = Path(__file__).with_name("calibrations") / "v1.toml"
ALGORITHM_REVISION = "hsqc-fid-1"
Pair = tuple[float, float]
Triple = tuple[float, float, float]


@dataclass(frozen=True)
class Instrument:
    h_mhz: float
    n_mhz: float
    h_sw_hz: float
    h_carrier_ppm: float
    pair_seconds: float
    start_c: tuple[float, ...]
    rates_per_s: tuple[float, ...]
    tau_factor: float
    power: float
    lag_s: float
    lag_s_per_k: float
    initial_fraction: float
    initial_sd: float


@dataclass(frozen=True)
class Instruments:
    bruker: Instrument
    varian: Instrument


@dataclass(frozen=True)
class Window:
    first_point: float
    baseline_points: int


@dataclass(frozen=True)
class Mode(Window):
    n_sw_hz: float
    n_carrier_ppm: float
    direct_points: int
    delay: float


@dataclass(frozen=True)
class Modes:
    states: Mode
    echo: Mode
    echo_full: Window
    rance_kay: Mode


@dataclass(frozen=True)
class Thermal:
    log_sd: float
    power_sd: float
    power_limits: Pair
    lag_sd_s: float
    turn_offset_s: float
    turn_sd_s: float
    cooling_factor: float
    cooling_power: float
    max_initial: float


@dataclass(frozen=True)
class Protein:
    instrument: str
    named: int
    low_n: int
    side_pairs: int
    extra: int
    strong_extra: int
    center: Pair
    spread: Pair
    slope: Pair
    slope_sd: Pair
    slope_rho: float
    bend_scale: Pair
    bend_span_k: float
    knots_c: tuple[float, ...]
    common_ppb: tuple[Pair, ...]
    intensity: float
    side_gain: float
    echo_side_gain: float
    weak_upper: float
    broad_penalty: float
    coupling_penalty: float
    side_sd_ppm: Triple
    first_side_shift_ppm: float

    @property
    def count(self):
        return self.named + 2 * self.side_pairs + self.extra


@dataclass(frozen=True)
class Proteins:
    GB3: Protein
    PDZ: Protein
    GB1: Protein

    def __getitem__(self, protein):
        if protein not in ("GB3", "PDZ", "GB1"):
            raise KeyError(protein)
        return getattr(self, protein)


@dataclass(frozen=True)
class Geometry:
    h_taper: Pair
    n_mix: Pair
    low_center: Pair
    low_sd: Pair
    first_center: Pair
    first_sd: Pair
    gb1_offset: Pair
    gb1_offset_sd: Pair
    pdz_cluster_size: int
    pdz_center: Pair
    pdz_sd: Pair
    h_limits: Pair
    n_limits: Pair
    side_mean: Triple
    slope_weight: float
    position_limit: float
    position_weight: Pair
    scan_slope_sd: Pair
    side_h_slope: float
    gb3_side_n_slope: float
    pdz_side_n_slope: float
    side_slope_sd: Pair
    bend_df: float
    bend_limit: float


@dataclass(frozen=True)
class Relaxation:
    gb3_h: Triple
    gb3_n: Pair
    gb3_loss: Pair
    gb3_echo_h: Pair
    gb3_slow_h: Pair
    gb3_linear_n_factor: float
    gb3_echo_n_factor: float
    gb3_fast_loss_factor: float
    gb3_echo_loss_factor: float
    pdz_h: Pair
    pdz_n: Pair
    pdz_loss: Triple
    pdz_fast_loss_per_k: float
    gb1_h: Triple
    gb1_n: Triple
    gb1_loss: Triple
    tail_probability: float
    broad_log_scale: Pair
    independent_log_sd: Pair
    tail_scale: Pair
    side_factor: float
    h_limits: Pair
    n_limits: Pair


@dataclass(frozen=True)
class Coupling:
    low_probability: float
    means_hz: Pair
    sd_hz: float
    side_hz: Pair
    limits_hz: Pair


@dataclass(frozen=True)
class Height:
    gb3_echo_gain: float
    gb3_slow_gain: float
    gb3_fast_gain: float
    pdz_echo_gain: float
    pdz_fast_gain: float
    pdz_states_cluster: float
    pdz_echo_cluster: float
    gb1_first_gain: float
    brightness_sd: float
    coupling_pivot_hz: float
    tail_penalty: float
    weak_lower: float
    scan_sd: float
    slope_sd_per_k: float
    tail_loss_per_k: float
    side_loss_per_k: float
    growth_probability: float
    dip_probability: float
    growth: Pair
    dip_center: Pair
    dip_depth: Pair
    dip_width: float
    receiver_sd: float
    gb3_linear_first: Pair
    other_linear_first: Pair
    gb3_first: Pair
    other_first: Pair
    jitter_sd: float
    bright_start: float
    bright_width: float
    gb1_warm_start_c: float
    gb1_warm_span_k: float
    bright_rate_per_s: float
    warm_rate_per_s: float
    rate_offset_per_s: float
    pivot_fraction: float


@dataclass(frozen=True)
class Receiver:
    phase_scan_sd: float
    phase_peak_sd: float
    dispersion_sd: float
    pivot_ppm: float
    echo_dispersion_slope: float
    fast_phase_slope: float
    ratio_sd: float
    phase_sd: float
    gb3_fast: Pair
    pdz_fast: Pair
    gb3_echo: Pair
    pdz_echo: Pair
    gb3_states: Pair
    pdz_states: Pair
    rance_kay: Pair


@dataclass(frozen=True)
class Background:
    solvent_half_points: int
    solvent_floor: float
    bruker_rho: float
    varian_rho: float
    varian_imaginary: float
    varian_noise: float
    varian_baseline: float
    gb3_level: float
    pdz_level: float
    echo_factor: float
    tail_scale: float
    tail_width_ppm: float
    aliphatic_band_ppm: Pair
    aliphatic_count: int
    aliphatic_centers_ppm: Pair
    aliphatic_width_ppm: float
    aliphatic_phase_sd: float
    aliphatic_level: float
    aliphatic_loss_per_k: float
    aliphatic_decay_per_pair: float
    gb3_water_ppm: float
    pdz_water_ppm: float
    water_width_ppm: float
    water_level: float


@dataclass(frozen=True)
class Transient:
    gb3_states: Pair
    gb3_states_cosine: float
    pdz_states: float
    rance_kay: Pair
    ripple: Pair
    gb3_full: float
    pdz_full: float
    pdz_echo: float
    gb3_fast: float
    gb3_slow: float
    gb3_offset: float
    gb3_cosine: float
    echo_second: float
    other_second: float


@dataclass(frozen=True)
class Gaps:
    block_fraction: float
    scatter_fraction: float
    start_fraction: float


@dataclass(frozen=True)
class Training:
    weights_64: Triple
    weights_128: Pair
    control_probability: float
    gb3_controls_c: tuple[float, ...]
    pdz_controls_c: tuple[float, ...]
    gb1_controls_c: tuple[float, ...]
    gb1_starts_c: tuple[float, ...]
    gb1_span_k: float
    ramp_probability: float
    pdz_64_ramp_probability: float
    cycle_probability: float
    slow_probability: float
    ramp_c: Pair
    gb3_steps_c: tuple[Pair, ...]
    pdz_steps_c: tuple[Pair, ...]
    extra_steps_128_c: tuple[Pair, ...]
    gap_probability: float
    crops_per_scan: int
    candidates_per_scan: int
    focus_probability: float
    h_crop_ppm: Pair
    n_crop_bins: float
    warp_sd: Pair
    shift_sd_pixels: float
    shift_relative_sd: float


@dataclass(frozen=True)
class Coarse:
    selection_height: float
    first_weight: float
    weak_floor: float
    error_df: float
    error_limit: float
    dispersion_bias: Pair
    x_error_pixels: Pair
    n_start_exponential_ppm: float
    n_start_ppm: float
    n_start_weak_ppm: float
    n_end_error_ppm: Pair
    gb1_bias: float
    other_bias: float
    split_bias: float
    scale_error: Pair
    scale_floor: float
    width_pixels: float
    width_split: float
    bruker_width_factor: float
    gaussian_mix: Pair
    mix_floor: float
    dispersion_factor: float
    smooth_fraction: float
    miss_scale: float
    phase_sd_rad: float


@dataclass(frozen=True)
class Settings:
    schema: int
    id: str
    instrument: Instruments
    mode: Modes
    thermal: Thermal
    protein: Proteins
    geometry: Geometry
    relaxation: Relaxation
    coupling: Coupling
    height: Height
    receiver: Receiver
    background: Background
    transient: Transient
    gaps: Gaps
    training: Training
    coarse: Coarse


@dataclass(frozen=True)
class Calibration(Settings):
    """The original bytes travel with the values, including to worker processes."""

    source: bytes = field(repr=False)

    @property
    def sha256(self):
        return hashlib.sha256(self.source).hexdigest()

    def archive(self, directory):
        (directory / "calibration.toml").write_bytes(self.source)

    def metadata(self, target):
        result = dict(
            calibration=dict(id=self.id, schema=self.schema, sha256=self.sha256),
            algorithm_revision=ALGORITHM_REVISION,
            algorithm_sha256=algorithm_digest(target),
        )
        if target in ("detector", "temporal"):
            result["training_policy"] = asdict(self.training)
        return result


@lru_cache(maxsize=3)
def algorithm_digest(target):
    """Identify changes in the generator independently of the numbers it reads."""
    root = Path(__file__).parent
    files = [
        root / name for name in ("calibration.py", "acquisition.py", "processing.py")
    ]
    if target == "standalone":
        files.extend(
            root.parent / "benchmarks" / f for f in ("generate.py", "conditioning.py")
        )
        files.extend(
            root.parent / "nmr_tracks" / f
            for f in ("spectrum.py", "reconstruct.py", "pairing.py", "experiments.py")
        )
    else:
        files.extend(
            root / f for f in ("stream.py", "kernels.py", "synthetic.py", "features.py")
        )
        if target == "temporal":
            files.extend(
                root / f for f in ("sequence_data.py", "windows.py", "sequence.py")
            )
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@lru_cache(maxsize=32)
def common_trend(group):
    """Compile each protein's temperature knots once, outside the sampling loop."""
    return PchipInterpolator(group.knots_c, group.common_ppb)


def _require(condition, path, message):
    if not condition:
        raise ValueError(f"{path} {message}")


def _decode(kind, value, path):
    """Use the declared dataclasses as a closed schema. Convert arrays to tuples."""
    if is_dataclass(kind):
        _require(isinstance(value, dict), path, "must be a table")
        expected = {f.name for f in fields(kind)}
        missing = expected - value.keys()
        unknown = value.keys() - expected
        if missing:
            raise ValueError(f"{path} missing fields {sorted(missing)}")
        if unknown:
            raise ValueError(f"{path} unknown fields {sorted(unknown)}")
        return kind(
            **{
                f.name: _decode(f.type, value[f.name], f"{path}.{f.name}")
                for f in fields(kind)
            }
        )

    if get_origin(kind) is tuple:
        _require(isinstance(value, list), path, "must be an array")
        types = get_args(kind)
        if types[-1] is Ellipsis:
            types = (types[0],) * len(value)
        _require(len(value) == len(types), path, f"needs {len(types)} entries")
        return tuple(
            _decode(t, item, f"{path}[{i}]")
            for i, (t, item) in enumerate(zip(types, value, strict=True))
        )

    if kind is float:
        _require(type(value) in (float, int), path, "must be numeric")
        value = float(value)
        _require(math.isfinite(value), path, "must be finite")
        name = path.split(".")[-1].split("[")[0]
        if name.endswith("_probability"):
            _require(0 <= value <= 1, path, "must be in [0, 1]")
        if name.endswith("_rho"):
            _require(-1 <= value <= 1, path, "must be in [-1, 1]")
        if "sd" in name.split("_"):
            _require(value >= 0, path, "requires a nonnegative spread")
    else:
        _require(type(value) is kind, path, f"must be {kind.__name__}")
    return value


def _positive(path, *values):
    _require(min(values) > 0, path, "requires positive values")


def _ordered(path, values):
    _require(
        len(values) >= 2 and all(a < b for a, b in zip(values, values[1:])),
        path,
        "must be strictly increasing",
    )


def _validate_instruments(c):
    for name in ("bruker", "varian"):
        inst = getattr(c.instrument, name)
        path = f"instrument.{name}"
        _positive(
            path,
            inst.h_mhz,
            inst.n_mhz,
            inst.h_sw_hz,
            inst.pair_seconds,
            inst.tau_factor,
            inst.power,
            *inst.rates_per_s,
        )
        _ordered(path + ".start_c", inst.start_c)
        _require(
            len(inst.start_c) == len(inst.rates_per_s), path, "needs a rate per start"
        )
        _require(
            0 <= inst.initial_fraction <= c.thermal.max_initial,
            path,
            "has an invalid initial fraction",
        )
        # Inference needs the amide window and the local rendering kernel margin.
        step = inst.h_sw_hz / inst.h_mhz / COLUMNS
        reach = (COLUMNS // 2 - 52) * step
        _require(
            inst.h_carrier_ppm - reach < 5.8 and inst.h_carrier_ppm + reach > 11.5,
            path,
            "must cover the amide band with room for the direct kernel",
        )

    for name in ("states", "echo", "echo_full", "rance_kay"):
        mode = getattr(c.mode, name)
        path = f"mode.{name}"
        _require(0 < mode.first_point <= 1, path, "invalid first point")
        _require(0 <= mode.baseline_points < COLUMNS, path, "invalid baseline length")
        if isinstance(mode, Mode):
            _positive(path, mode.n_sw_hz)
            _require(
                2 <= mode.direct_points <= COLUMNS // 2, path, "invalid direct length"
            )
            _require(
                mode.delay == (0.5 if name == "states" else 0),
                path,
                "delay disagrees with the FT1 quadrature convention",
            )

    t = c.thermal
    _ordered("thermal.power_limits", t.power_limits)
    _positive("thermal", t.power_limits[0], t.cooling_factor, t.cooling_power)
    _require(0 <= t.max_initial < 1, "thermal.max_initial", "must be in [0, 1)")


def _validate_populations(c):
    g = c.geometry
    _ordered("geometry.h_limits", g.h_limits)
    _ordered("geometry.n_limits", g.n_limits)
    _require(g.n_mix[1] >= 0, "geometry.n_mix", "invalid independent spread")
    _positive(
        "geometry",
        *g.h_taper,
        g.bend_df,
        g.bend_limit,
        g.position_limit,
        g.pdz_cluster_size,
    )
    for name in ("GB3", "PDZ", "GB1"):
        p = c.protein[name]
        path = f"protein.{name}"
        instrument = "varian" if name == "GB1" else "bruker"
        _require(
            p.instrument == instrument, path, f"requires {instrument} acquisition modes"
        )
        special = g.pdz_cluster_size if name == "PDZ" else int(name == "GB1")
        _require(
            0 <= p.low_n < p.named - special
            and 0 <= p.strong_extra <= p.extra
            and p.side_pairs >= 0,
            path,
            "has inconsistent peak counts",
        )
        _positive(
            path, *p.spread, p.intensity, p.bend_span_k, p.side_gain, p.echo_side_gain
        )
        _require(min(p.bend_scale) >= 0, path, "has a negative bend scale")
        _require(
            0 < c.height.weak_lower <= p.weak_upper,
            path,
            "invalid weak intensity range",
        )
        _ordered(path + ".knots_c", p.knots_c)
        _require(
            p.knots_c[0] == 25 and len(p.knots_c) == len(p.common_ppb),
            path,
            "needs one offset pair per knot starting at 25 C",
        )
        common_trend(p)

    r = c.relaxation
    _ordered("relaxation.h_limits", r.h_limits)
    _ordered("relaxation.n_limits", r.n_limits)
    _positive(
        "relaxation",
        r.gb1_h[2],
        r.gb1_n[2],
        r.h_limits[0],
        r.n_limits[0],
        r.side_factor,
        r.gb3_linear_n_factor,
        r.gb3_echo_n_factor,
    )
    _require(
        r.h_limits[1] <= MAX_RATE_H, "relaxation.h_limits", "exceeds the kernel bank"
    )
    j = c.coupling
    _ordered("coupling.limits_hz", j.limits_hz)
    _ordered("coupling.side_hz", j.side_hz)
    _require(
        j.limits_hz[0] >= 0 and j.side_hz[0] >= 0, "coupling", "must be nonnegative"
    )
    h = c.height
    for name in (
        "growth",
        "dip_center",
        "dip_depth",
        "gb3_linear_first",
        "other_linear_first",
        "gb3_first",
        "other_first",
    ):
        _ordered("height." + name, getattr(h, name))
    _require(
        h.growth_probability + h.dip_probability <= 1,
        "height",
        "event probabilities exceed one",
    )
    _require(
        0 <= h.dip_center[0] < h.dip_center[1] <= 1 and h.dip_depth[0] >= 0,
        "height",
        "invalid dip center or depth",
    )
    _positive(
        "height",
        h.dip_width,
        h.bright_width,
        h.gb1_warm_span_k,
        h.gb3_fast_gain,
        h.gb3_slow_gain,
        h.gb3_echo_gain,
        h.pdz_fast_gain,
        h.pdz_echo_gain,
        h.pdz_states_cluster,
        h.pdz_echo_cluster,
        h.gb1_first_gain,
        h.gb3_linear_first[0],
        h.other_linear_first[0],
        h.gb3_first[0],
        h.other_first[0],
    )
    _positive(
        "effective N rate",
        r.n_limits[0]
        + h.rate_offset_per_s
        + min(0, h.bright_rate_per_s, h.bright_rate_per_s + h.warm_rate_per_s),
    )


def _validate_policy(c):
    m = c.gaps
    _require(
        0 <= m.block_fraction < 1
        and 0 <= m.start_fraction <= 1 - m.block_fraction
        and 0 <= m.scatter_fraction < 1
        and all(
            int(n * m.block_fraction) + int(n * m.scatter_fraction) <= n - 2
            for n in (64, 128)
        ),
        "gaps",
        "invalid lengths or block start",
    )
    t = c.training
    for name in ("weights_64", "weights_128"):
        w = getattr(t, name)
        _require(
            min(w) >= 0 and 0 < sum(w) < math.inf, f"training.{name}", "invalid weights"
        )
    for starts in (
        t.gb3_controls_c,
        t.pdz_controls_c,
        t.gb1_controls_c,
        t.gb1_starts_c,
    ):
        _require(
            starts and min(starts) >= 25 and max(starts) <= 50,
            "training",
            "invalid temperatures",
        )
    _positive("training", t.gb1_span_k, t.crops_per_scan, t.candidates_per_scan)
    _require(
        max(t.gb1_starts_c) + t.gb1_span_k <= 50, "training.gb1_span_k", "exceeds 50 C"
    )
    _require(
        t.gb3_steps_c and t.pdz_steps_c,
        "training",
        "needs at least one step per protein",
    )
    for start, hot in (t.ramp_c, *t.gb3_steps_c, *t.pdz_steps_c, *t.extra_steps_128_c):
        _require(25 <= start < hot <= 50, "training", "invalid heating step")
    smallest = min(c.protein[name].count for name in ("GB3", "PDZ", "GB1"))
    _require(
        max(t.crops_per_scan, t.candidates_per_scan) <= smallest,
        "training",
        "too many samples without replacement",
    )
    _ordered("training.h_crop_ppm", t.h_crop_ppm)
    _require(t.n_crop_bins >= 0, "training.n_crop_bins", "must be nonnegative")
    k = c.coarse
    _require(
        min(
            *k.x_error_pixels,
            *k.n_end_error_ppm,
            *k.scale_error,
            k.n_start_exponential_ppm,
            k.n_start_ppm,
            k.n_start_weak_ppm,
        )
        >= 0,
        "coarse",
        "invalid fit error scale",
    )
    _positive(
        "coarse",
        k.selection_height,
        k.weak_floor,
        k.error_df,
        k.error_limit,
        k.scale_floor,
        k.width_pixels,
        k.bruker_width_factor,
        k.smooth_fraction,
    )
    _require(
        0 <= k.miss_scale <= k.scale_floor
        and 0 <= k.mix_floor <= 1
        and k.first_weight >= 0
        and k.width_split >= 0,
        "coarse",
        "invalid fit weights",
    )


def _validate(c):
    _require(c.schema == 1, "schema", "unsupported version")
    _require(
        re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", c.id),
        "id",
        "invalid calibration identifier",
    )
    _validate_instruments(c)
    _validate_populations(c)
    _validate_policy(c)
    for f in fields(c.receiver):
        value = getattr(c.receiver, f.name)
        if isinstance(value, tuple):
            _positive("receiver." + f.name, value[0])
    b = c.background
    _ordered("background.aliphatic_band_ppm", b.aliphatic_band_ppm)
    _ordered("background.aliphatic_centers_ppm", b.aliphatic_centers_ppm)
    _positive(
        "background",
        b.tail_width_ppm,
        b.aliphatic_width_ppm,
        b.water_width_ppm,
        b.varian_noise,
    )
    _require(
        b.aliphatic_count >= 0 and b.solvent_half_points >= 0,
        "background",
        "negative count",
    )
    for level in (b.gb3_level, b.pdz_level):
        _require(
            0 <= level < 1 and 0 <= level * b.echo_factor < 1,
            "background",
            "invalid baseline amplitude",
        )


def parse_calibration(source):
    settings = _decode(Settings, tomllib.loads(source.decode("utf-8")), "calibration")
    _validate(settings)
    return Calibration(**vars(settings), source=source)


@lru_cache(maxsize=1)
def default_calibration():
    return parse_calibration(DEFAULT_FILE.read_bytes())


def load_calibration(path=None):
    """Resolve the default once. Explicit paths may change between invocations."""
    if path is None:
        return default_calibration()
    return parse_calibration(Path(path).read_bytes())
