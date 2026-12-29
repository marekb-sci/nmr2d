"""Generate a full synthetic FT1, conventional plane, peak lists and dense truth."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from nmr_learning.acquisition import (
    COLUMNS,
    ENSEMBLES,
    PROFILES,
    PROTEINS,
    Population,
    draw,
    protocol,
)
from nmr_learning.processing import (
    background,
    correct_baseline,
    distort,
    instrument,
    noise_scale,
    transform,
)
from nmr_tracks import Spectrum
from nmr_tracks.artifacts import digest, output_directory, read_csv
from nmr_tracks.experiments import read_catalog
from nmr_tracks.pairing import read_list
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


def catalog():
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
        )
        yield exp, p


def _anchor(pop, seed, reference_list):
    """Translate drawn paths using only a stable list at the nominal start."""
    p = pop.protocol
    entries = read_list(reference_list, include_height=True)
    labels, excluded = [], []
    for label, (h, n, _) in sorted(entries.items()):
        in_band = 5.8 <= h <= 11.5 and abs(n - p.n_carrier) < p.n_sw / (2 * p.n_mhz)
        if in_band:
            labels.append(label)
        else:
            excluded.append(label)
    capacity = int(pop.named.sum())
    if not 1 <= len(labels) <= capacity:
        raise ValueError(f"Expected 1 to {capacity} assigned in-band reference peaks")

    # The first measured pair can already be warm. Replay a stable control
    # with the same latent population to find the nominal start coordinates.
    pairs = 128 if p.protein == "PDZ" else 64
    stable = protocol(p.protein, "control", pairs, start_c=p.start_c)
    cold = draw(stable, np.random.default_rng(seed))
    points = np.array([entries[label][:2] for label in labels])
    start = cold.path[cold.named, 0]
    spread = np.array(ENSEMBLES[p.protein].spread)
    cost = cdist(points / spread, start / spread, "sqeuclidean")
    heights = [entries[label][2] for label in labels]
    use_rank = len(set(heights)) > 1 and all(v is not None and v > 0 for v in heights)
    if use_rank:
        # Match relative brightness without carrying over the FT2 gain.
        # A uniform fractional rank has variance 1/12.
        observed = (rankdata(heights) - 0.5) / len(labels)
        drawn = (rankdata(cold.height[cold.named].mean(1)) - 0.5) / capacity
        cost += 12 * (observed[:, None] - drawn) ** 2
    rows, indices = linear_sum_assignment(cost)
    path = pop.path.copy()
    path[indices] += (points[rows] - start[indices])[:, None]
    named = np.zeros_like(pop.named)
    named[indices] = True
    names = {int(i): labels[j] for j, i in zip(rows, indices, strict=True)}
    info = dict(
        sha256=digest(reference_list),
        temperature_c=p.start_c,
        used_height_ranks=use_rank,
        outside_window=excluded,
    )
    return replace(pop, path=path, named=named), names, info


def _header(p):
    head = np.zeros(512, dtype="<f4")
    head[1:3] = 0xEEEEEEEE, 2.345
    head[9] = 2
    head[16:18].view("S8")[0] = b"1H"
    head[18:20].view("S8")[0] = b"15N"
    head[24:28] = 2, 1, 3, 4
    head[[15, 32, 51, 54, 56, 81, 82, 220, 399, 413, 442]] = 1
    head[256] = 2
    head[66:68] = 4.773, p.n_carrier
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
):
    """Keep the peak draw, imperfections and noise paired across scenarios."""
    rng = np.random.default_rng(seed)
    pop = draw(
        p, rng, trajectory=trajectory, amplitude=amplitude, bright_loss=bright_loss
    )
    reference = None
    if reference_list is None:
        labels = {int(i): f"S{i + 1}N-H" for i in np.flatnonzero(pop.named)}
    else:
        pop, labels, reference = _anchor(pop, seed, Path(reference_list))
    ratio, phase = instrument(p, rng)
    clean = correct_baseline(distort(transform(pop), ratio, phase), p)
    signal = clean + background(p, rng, transient=transient)
    if missing:
        signal[p.pairs // 3 : p.pairs // 3 + p.pairs // 16] = 0
        signal[rng.choice(p.pairs, p.pairs // 10, replace=False)] = 0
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
):
    example = simulate(
        p,
        seed,
        trajectory=trajectory,
        amplitude=amplitude,
        missing=missing,
        reference_list=reference_list,
    )
    s, pop = example.spectrum, example.truth
    output_directory(folder)
    _write_ft1(folder / "test.ft1", s)
    write_ft2(folder / "test.ft2", s, s.conventional(), "Simulated HSQC")
    meta = dict(
        protocol=asdict(p),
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
    cli.add_argument("--like", help="use catalog settings, e.g. GB3/30_unstable")
    cli.add_argument(
        "--reference-list",
        type=Path,
        help="optional SPARKY list at the nominal starting temperature",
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
        keys = ("protein", "profile", "pairs", "start_c", "hot_c", "mode")
        settings = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
        if args.like:
            if settings or args.slow:
                cli.error("Use --like or manual protocol settings, separately")
            presets = {exp.name: p for exp, p in catalog()}
            if args.like not in presets:
                cli.error("Choose an experiment listed in docs/results/inputs.csv")
            p = replace(presets[args.like], pair_seconds=args.pair_seconds)
        else:
            p = protocol(**settings, slow=args.slow, pair_seconds=args.pair_seconds)
        example = generate(
            args.out,
            p,
            args.seed,
            trajectory=args.trajectory,
            amplitude=args.amplitude,
            missing=args.missing,
            reference_list=args.reference_list,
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
