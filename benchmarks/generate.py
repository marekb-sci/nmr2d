"""Generate a full synthetic FT1, conventional plane, peak lists and dense truth."""

import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from benchmarks.conditioning import anchor
from nmr_learning.acquisition import (
    COLUMNS,
    PROFILES,
    PROTEINS,
    Population,
    draw,
    protocol,
)
from nmr_learning.calibration import load_calibration
from nmr_learning.processing import (
    background,
    correct_baseline,
    distort,
    instrument,
    noise_scale,
    transform,
)
from nmr_tracks import Spectrum
from nmr_tracks.artifacts import output_directory, read_csv
from nmr_tracks.experiments import read_catalog
from nmr_tracks.reconstruct import write_ft2


@dataclass(frozen=True)
class Simulation:
    spectrum: Spectrum
    truth: Population
    clean: np.ndarray  # noiseless peaks, including unobserved increments
    ratio: float
    phase: float
    labels: dict[int, str]
    reference: dict | None

    @property
    def hot_index(self):
        g = self.truth.fraction
        return int(g.argmax()) if g[-1] < g.max() else len(g) - 1


def catalog(calibration=None):
    """Recreate protocol settings from public metadata, without raw spectra."""
    modes = {r["experiment"]: r for r in read_csv(Path("docs/results/inputs.csv"))}
    for exp in read_catalog() + read_catalog("gb1.csv"):
        meta = modes[exp.name]
        p = protocol(
            exp.protein,
            "control" if exp.control else exp.profile,
            int(meta["pairs"]),
            start_c=exp.start,
            hot_c=exp.hot,
            mode=meta["mode"],
            slow="slow" in exp.name,
            calibration=calibration,
        )
        yield exp, p


def _header(p):
    head = np.zeros(512, dtype="<f4")
    head[1:3] = 0xEEEEEEEE, 2.345
    head[9] = 2
    head[16:18].view("S8")[0] = b"1H"
    head[18:20].view("S8")[0] = b"15N"
    head[24:28] = 2, 1, 3, 4
    head[[15, 32, 51, 54, 56, 81, 82, 220, 399, 413, 442]] = 1
    head[256] = 2
    head[66:68] = p.h_carrier, p.n_carrier
    head[79:81] = COLUMNS // 2 + 1, p.pairs // 2 + 1
    head[[95, 386]] = p.direct_points
    head[[96, 97, 99, 108]] = COLUMNS, COLUMNS // 2, COLUMNS, -COLUMNS
    head[[100, 119, 218, 229]] = p.h_sw, p.h_mhz, p.n_mhz, p.n_sw
    head[101] = p.h_mhz * (p.h_left - (COLUMNS - 1) * p.h_step)
    head[249] = p.n_mhz * p.n_carrier - p.n_sw * (0.5 - 1 / p.pairs)
    head[[219, 387, 428, 443]] = p.pairs
    head[415:419] = 0.5, 1, 1, p.first_point - 1
    return head


def simulate(
    p,
    seed,
    *,
    trajectory="curved",
    amplitude="variable",
    missing=False,
    bright_loss=True,
    transient=True,
    reference_list=None,
    reference_ft1=None,
):
    """Keep the peak draw, imperfections and noise paired across scenarios."""
    rng = np.random.default_rng(seed)
    pop = draw(
        p, rng, trajectory=trajectory, amplitude=amplitude, bright_loss=bright_loss
    )
    reference = None
    if reference_list is None:
        if reference_ft1 is not None:
            raise ValueError(
                "--reference-ft1 requires a --reference-list at the same temperature"
            )
        labels = {int(i): f"S{i + 1}N-H" for i in np.flatnonzero(pop.named)}
    else:
        pop, labels, reference = anchor(pop, seed, Path(reference_list), reference_ft1)
    ratio, phase = instrument(p, rng)
    clean = correct_baseline(distort(transform(pop), ratio, phase), p)
    signal = clean + background(p, rng, transient=transient)
    if missing:
        gaps = p.calibration.gaps
        start = int(p.pairs * gaps.start_fraction)
        signal[start : start + int(p.pairs * gaps.block_fraction)] = 0
        scattered = int(p.pairs * gaps.scatter_fraction)
        signal[rng.choice(p.pairs, scattered, replace=False)] = 0
    scale = noise_scale(signal, p)
    spectrum = Spectrum(
        signal / scale,
        p.h_left,
        p.h_step,
        p.n_carrier,
        p.n_step,
        p.n_sw,
        p.delay,
        float(scale),
        p.h_mhz,
        p.n_mhz,
        p.mode,
        pipe_header=_header(p),
    )
    truth = replace(pop, height=pop.height / scale)
    return Simulation(spectrum, truth, clean / scale, ratio, phase, labels, reference)


def _write_ft1(path, s):
    signal = s.signal * s.noise
    if s.mode == "states":
        signal[::2] *= -1
    elif s.mode == "echo":
        signal *= -1j
    data = np.empty((2 * len(signal), COLUMNS), dtype="<f4")
    data[::2], data[1::2] = signal.real, signal.imag
    head = s.pipe_header.copy()
    head[250] = 1
    head[[247, 251]] = data.max()
    head[[248, 252]] = data.min()
    with path.open("wb") as stream:
        head.tofile(stream)
        data.tofile(stream)


def generate(
    folder,
    p,
    seed,
    *,
    trajectory="curved",
    amplitude="variable",
    missing=False,
    reference_list=None,
    reference_ft1=None,
):
    example = simulate(
        p,
        seed,
        trajectory=trajectory,
        amplitude=amplitude,
        missing=missing,
        reference_list=reference_list,
        reference_ft1=reference_ft1,
    )
    s, pop = example.spectrum, example.truth
    output_directory(folder)
    p.calibration.archive(folder)
    _write_ft1(folder / "test.ft1", s)
    write_ft2(folder / "test.ft2", s, s.conventional(), "Simulated HSQC")
    meta = dict(
        **p.calibration.metadata("standalone"),
        protocol={k: v for k, v in vars(p).items() if k != "calibration"},
        resolved_pair_seconds=float(p.seconds[1]),
        generator_options=dict(bright_loss=True, transient=True),
        numpy=np.__version__,
        seed=seed,
        trajectory=trajectory,
        amplitude=amplitude,
        missing=missing,
        hot_increment=example.hot_index,
        achieved_start_c=float(pop.temperature[0]),
        achieved_hot_c=float(pop.temperature.max()),
        peaks=len(pop.path),
        named=int(pop.named.sum()),
        noise=s.noise,
        ratio=example.ratio,
        phase_rad=example.phase,
        reference=example.reference,
    )
    (folder / "simulation.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.savetxt(folder / "temperatures.txt", pop.temperature, fmt="%.17g")
    for name, j in (("start", 0), ("hot", example.hot_index)):
        with (folder / f"{name}.list").open("w") as stream:
            stream.write("Assignment w1 w2\n")
            for i in np.flatnonzero(pop.named):
                h, n = pop.path[i, j]
                stream.write(f"{example.labels[i]} {n:.8f} {h:.8f}\n")
    with (folder / "truth.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "peak",
                "named",
                "increment",
                "observed",
                "seconds",
                "t1_s",
                "temperature_c",
                "fraction",
                "h_ppm",
                "n_ppm",
                "height_noise_units",
                "r2_h_per_s",
                "r2_n_per_s",
                "coupling_hz",
                "phase_rad",
                "dispersion",
                "assignment",
            ]
        )
        observed = np.any(s.signal, axis=1)
        seconds, t1 = p.seconds, p.t1
        for i, path in enumerate(pop.path):
            for j, (h, n) in enumerate(path):
                writer.writerow(
                    [
                        i + 1,
                        int(pop.named[i]),
                        j,
                        int(observed[j]),
                        seconds[j],
                        t1[j],
                        pop.temperature[j],
                        pop.fraction[j],
                        h,
                        n,
                        pop.height[i, j],
                        pop.rate_h[i, j],
                        pop.rate_n[i, j],
                        pop.coupling[i],
                        pop.phase[i],
                        pop.dispersion[i],
                        example.labels.get(i, ""),
                    ]
                )
    return example


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--calibration", type=Path, help="complete TOML snapshot (default bundled v1)"
    )
    cli.add_argument("--like", help="use catalog settings, e.g. GB3/30_unstable")
    cli.add_argument(
        "--reference-list",
        type=Path,
        help="optional SPARKY list at the nominal starting temperature",
    )
    cli.add_argument(
        "--reference-ft1",
        type=Path,
        help="optional stable spectrum at the nominal start, requires --reference-list",
    )
    cli.add_argument("--protein", choices=PROTEINS, help="default GB3")
    cli.add_argument("--profile", choices=PROFILES, help="default exponential")
    cli.add_argument("--pairs", type=int, choices=(64, 128), help="default 64")
    cli.add_argument("--start-c", type=float, help="default 25")
    cli.add_argument("--hot-c", type=float)
    cli.add_argument("--mode", choices=("states", "echo", "rance-kay"))
    cli.add_argument("--slow", action="store_true", help="GB3 slow linear ramp")
    cli.add_argument(
        "--pair-seconds", type=float, help="override nominal time per pair"
    )
    cli.add_argument("--trajectory", choices=("linear", "curved"), default="curved")
    cli.add_argument(
        "--amplitude", choices=("constant", "intrinsic", "variable"), default="variable"
    )
    cli.add_argument(
        "--missing", action="store_true", help="mask scattered and contiguous pairs"
    )
    cli.add_argument("--seed", type=int, default=347)
    args = cli.parse_args(argv)
    try:
        calibration = load_calibration(args.calibration)
        keys = ("protein", "profile", "pairs", "start_c", "hot_c", "mode")
        settings = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
        if args.like:
            if settings or args.slow:
                cli.error("Use --like or manual protocol settings, separately")
            presets = {exp.name: p for exp, p in catalog(calibration)}
            if args.like not in presets:
                cli.error("Choose an experiment listed in docs/results/inputs.csv")
            p = replace(presets[args.like], pair_seconds=args.pair_seconds)
        else:
            p = protocol(
                **settings,
                slow=args.slow,
                pair_seconds=args.pair_seconds,
                calibration=calibration,
            )
        example = generate(
            args.out,
            p,
            args.seed,
            trajectory=args.trajectory,
            amplitude=args.amplitude,
            missing=args.missing,
            reference_list=args.reference_list,
            reference_ft1=args.reference_ft1,
        )
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    if example.reference and example.reference["outside_window"]:
        print("Excluded out-of-band labels", *example.reference["outside_window"])
    print(
        f"Generated {len(example.truth.path)} peaks in {args.out} "
        f"({p.mode}, hottest pair {example.hot_index})"
    )


if __name__ == "__main__":
    main()
