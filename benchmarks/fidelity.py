"""Compare synthetic and measured complex FT1s without fitting a trajectory model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks import generate, trajectories
from benchmarks.generate import catalog
from nmr_learning.calibration import load_calibration
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import output_directory, write_csv
from nmr_tracks.experiments import stable_path
from nmr_tracks.temperature import envelope_shift

# Reserve complete acquisitions for the final comparison. The earlier, published
# audit already summarized all collections, so this is an internal split.
CHECKS = {
    "GB3/35_unstable",
    "GB3/45_unstable",
    "GB3/25_to_45_unstable_128_t1_points",
    "GB3/GB3_unstable_25_to_37.7_to_25_N64",
    "GB3/linear_25_to_37.7_N128.fid",
    "GB3/30_stable",
    "GB3/37.7_stable",
    "GB3/40_stable",
    "PDZ/35_unstable",
    "PDZ/25_to_35_unstable",
    "PDZ/PDZ_unstable_25_to_37.7_to_25_N64",
    "PDZ/linear_25_to_37.7_N128_fast",
    "PDZ/30_stable",
    "PDZ/37.7_stable",
    "GB1/gNhsqc_35stC_unstable.fid",
    "GB1/gNhsqc_45stC_unstable.fid",
    "GB1/gNhsqc_30stC_stable.fid",
    "GB1/gNhsqc_40stC_stable.fid",
    "GB1/gNhsqc_50stC_stable.fid",
}


def band(s, low, high):
    h = s.proton(np.arange(s.signal.shape[1]))
    return s.signal[:, (h > low) & (h < high)]


def correlation(left, right):
    x, y = left - left.mean(), right - right.mean()
    return np.vdot(x, y).real / (np.linalg.norm(x) * np.linalg.norm(y))


def background_stats(z):
    return {
        "noise_lag1": correlation(z[:, 1:], z[:, :-1]),
        "noise_lag2": correlation(z[:, 2:], z[:, :-2]),
        "noise_lag8": correlation(z[:, 8:], z[:, :-8]),
        "noise_rows": correlation(z[1:], z[:-1]),
        "noise_q999": np.quantile(abs(z), 0.999),
    }


def off_peak(s, measured):
    """Secondary checks for the early solvent-region signal outside the amides."""
    h = s.proton(np.arange(s.signal.shape[1]))
    use = (h < -0.3) | ((h > 2.65) & (h < 5.94)) | (h > 11.1)
    early = s.signal[:2, use]
    rms = np.sqrt(np.mean(abs(early) ** 2, axis=1))
    diff = np.sqrt(np.mean(abs(early - measured.signal[:2, use]) ** 2, axis=1))
    return dict(
        first_rms=rms[0],
        second_rms=rms[1],
        first_difference=diff[0],
        second_difference=diff[1],
        low_q999=np.quantile(abs(band(s, -1.5, -0.5)), 0.999),
        high_q999=np.quantile(abs(band(s, 11.5, 12.5)), 0.999),
    )


def power_cdf(h, n, plane):
    """Project normalized FT2 power along twelve directions in a common Hz frame."""
    # Both spectrometers operate near 600/60 MHz. Restrict both axes to
    # the intersection of the historical and experimental spectral widths.
    use = (n > 100) & (n < 134)
    x = 600 * (h - 8.5)
    y = 60 * (n[use, None] - 117)
    weights = np.square(plane[use]).ravel()
    weights /= weights.sum()
    cdf = []
    for angle in np.arange(12) * np.pi / 12:
        hz = x * np.cos(angle) + y * np.sin(angle)
        index = 1500 + np.rint(hz).astype(int).ravel()
        cdf.append(np.cumsum(np.bincount(index, weights, minlength=3001)))
    return np.array(cdf)


def power_distances(cdf, reference):
    """Integral of absolute CDF difference, at 1 Hz resolution."""
    distances = abs(cdf - reference).sum(1)
    return dict(
        power_h_hz=distances[0],
        power_n_hz=distances[6],
        power_sliced_hz=distances.mean(),
    )


def descriptors(s, profile, *, blank=None):
    """Compare the common 7–10 ppm window, including shoulders and overlap."""
    z = band(s, 7, 10)
    if blank is None:
        blank = band(s, -2.5, -1.5)
    n = len(z)
    amplitude = abs(z)
    power = amplitude**2
    rms = np.sqrt(power.mean(axis=1))
    # Window both data sources identically and compare *signed* indirect FT.
    plane = s.conventional(size=2 * n) / s.noise
    h = s.proton(np.arange(plane.shape[1]))
    use = (h > 7) & (h < 10)
    plane = plane[:, use]
    cdf = power_cdf(h[use], s.nitrogen((n - np.arange(2 * n)) / 2), plane)
    negative = np.minimum(plane, 0)
    singular = np.linalg.svd(z, compute_uv=False)
    energy = singular**2 / np.sum(singular**2)
    shift = envelope_shift(z)
    if profile == "cycle":
        travel = np.median(shift[n // 2 - 2 : n // 2 + 3])
    else:
        travel = np.median(shift[-3:])
    stats = dict(
        **background_stats(blank),
        amplitude_q50=np.median(amplitude),
        amplitude_q90=np.quantile(amplitude, 0.90),
        amplitude_q99=np.quantile(amplitude, 0.99),
        rms=np.sqrt(power.mean()),
        late_early=np.median(rms[-n // 4 :]) / np.median(rms[: n // 4]),
        first_pair=rms[0] / np.median(rms[1:5]),
        signal_lag1=correlation(z[:, 1:], z[:, :-1]),
        signal_lag3=correlation(z[:, 3:], z[:, :-3]),
        signal_rows=correlation(z[1:], z[:-1]),
        effective_rank=1 / np.sum(energy**2),
        negative_power=np.sum(negative**2) / np.sum(plane**2),
        ft2_top_1pct=np.sum(plane[plane >= np.quantile(plane, 0.99)] ** 2)
        / np.sum(plane**2),
        motion_ppb=-1000 * s.h_step * travel,
    )
    return stats, cdf


def compare(job):
    exp, p, repeats, seed, use_reference, control = job
    measured = read_ft1(exp.path, p.mode, (-8, 18), carriers=exp.carriers)
    info = dict(
        experiment=exp.name,
        protein=p.protein,
        pairs=p.pairs,
        profile=p.profile,
        split="check" if exp.name in CHECKS else "development",
    )
    stats, reference = descriptors(measured, p.profile)
    rows = [
        dict(
            **info,
            source="measured",
            seed="",
            **stats,
            **power_distances(reference, reference),
        )
    ]
    background = [
        dict(**info, source="measured", seed="", **off_peak(measured, measured))
    ]
    for i in range(repeats):
        trial = seed + i
        old = trajectories.simulate(
            p.profile, p.pairs, trial, crowded=True, delay=p.delay, amplitude="variable"
        )
        # The historical 400-column scan does not span the blank band. Draw
        # an independent patch of its unit, uncorrelated receiver noise.
        rng = np.random.default_rng([trial, 123])
        shape = band(measured, -2.5, -1.5).shape
        blank = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        original = generate.simulate(p, trial, bright_loss=False, transient=False)
        before = generate.simulate(p, trial, transient=False)
        new = generate.simulate(p, trial)
        spectra = [
            ("legacy", old.spectrum, blank),
            ("initial", original.spectrum, None),
            ("no_transient", before.spectrum, None),
            ("calibrated", new.spectrum, None),
        ]
        if use_reference:
            path = stable_path(exp, p.start_c)
            anchored = generate.simulate(p, trial, reference_list=path)
            spectra.append(("anchored", anchored.spectrum, None))
            if control is not None:
                example = generate.simulate(
                    p, trial, reference_list=path, reference_ft1=control
                )
                spectra.append(("conditioned", example.spectrum, None))
        for name, spec, noise in spectra:
            if name in ("no_transient", "calibrated"):
                background.append(
                    dict(**info, source=name, seed=trial, **off_peak(spec, measured))
                )
            stats, cdf = descriptors(spec, p.profile, blank=noise)
            rows.append(
                dict(
                    **info,
                    source=name,
                    seed=trial,
                    **stats,
                    **power_distances(cdf, reference),
                )
            )
    return rows, background


def distribution(actual, samples):
    """CRPS and central interval coverage for equally weighted simulations."""
    low, high = np.quantile(samples, [0.1, 0.9], axis=1)
    absolute = np.abs(samples - actual[:, None]).mean(axis=1)
    # Half the mean pairwise distance, without a quadratic array.
    count = samples.shape[1]
    weights = (2 * np.arange(count) + 1 - count) / count
    spread = (np.sort(samples, axis=1) * weights).mean(axis=1)
    return np.mean(absolute - spread), int(np.sum((low <= actual) & (actual <= high)))


def summarize(rows, *, intervals=False, baseline="legacy", candidate="calibrated"):
    """Give each acquisition one vote regardless of size or repetition count."""
    measured = {r["experiment"]: r for r in rows if r["source"] == "measured"}
    sources = list(
        dict.fromkeys(r["source"] for r in rows if r["source"] != "measured")
    )
    metadata = {
        "experiment",
        "protein",
        "pairs",
        "profile",
        "split",
        "source",
        "seed",
        "windows",
    }
    for metric in rows[0]:
        if metric in metadata:
            continue
        for split in ("development", "check"):
            names = [name for name, row in measured.items() if row["split"] == split]
            if not names:
                continue
            actual = np.array([float(measured[name][metric]) for name in names])
            summary = dict(
                split=split, metric=metric, scans=len(names), measured=np.median(actual)
            )
            errors = {}
            for source in sources:
                samples = np.array(
                    [
                        [
                            float(r[metric])
                            for r in rows
                            if r["experiment"] == name and r["source"] == source
                        ]
                        for name in names
                    ]
                )
                errors[source] = np.mean(abs(samples - actual[:, None]), axis=1)
                summary[source] = np.median(samples)
                summary[source + "_mae"] = np.mean(errors[source])
                if intervals:
                    # The last three distances use the measurement itself.
                    # Only individual descriptors have a predictive interval.
                    crps, covered = (
                        ("", "")
                        if metric.startswith("power_")
                        else distribution(actual, samples)
                    )
                    summary[source + "_crps"] = crps
                    summary[source + "_covered"] = covered
            gain = errors[baseline] - errors[candidate]
            summary["improved_scans"] = int(np.sum(gain > 0))
            if len(gain) > 1:
                # Omit whole acquisitions so paired draws always stay together.
                remaining = (gain.sum() - gain) / (len(gain) - 1)
                summary["min_leave_one_out_gain"] = remaining.min()
                summary["max_leave_one_out_gain"] = remaining.max()
            if "anchored" in errors:
                summary["anchored_improved_scans"] = int(
                    np.sum(errors["anchored"] < errors["calibrated"])
                )
            yield summary


def compare_starting_information(rows, conditioned):
    """Compare the same changing scans at three levels of starting information."""
    changing = [
        r
        for r in rows
        if r["profile"] != "control" and r["source"] not in ("initial", "no_transient")
    ]
    return summarize(
        changing + conditioned,
        intervals=True,
        baseline="anchored",
        candidate="conditioned",
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=16)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument(
        "--reference-lists",
        action="store_true",
        help="separately evaluate conditioning on stable starting lists",
    )
    cli.add_argument(
        "--reference-spectra",
        action="store_true",
        help="also condition changing scans on separate stable FT1s at the start",
    )
    cli.add_argument("--split", choices=("all", "development", "check"), default="all")
    cli.add_argument("--calibration", type=Path)
    args = cli.parse_args(argv)
    if min(args.workers, args.repeats) < 1:
        cli.error("Use positive worker and repeat counts")
    calibration = load_calibration(args.calibration)
    output_directory(args.out)
    calibration.archive(args.out)
    settings = list(catalog(calibration))
    controls = {(e.protein, e.start): e.path for e, _ in settings if e.control}
    jobs = []
    for i, (exp, p) in enumerate(settings):
        if args.split != "all" and (exp.name in CHECKS) != (args.split == "check"):
            continue
        use_list = args.reference_lists or args.reference_spectra
        control = None
        if args.reference_spectra and not exp.control:
            control = controls[exp.protein, exp.start]
        jobs.append((exp, p, args.repeats, 814203 + 10000 * i, use_list, control))
    rows, background = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for batch, off in pool.map(compare, jobs):
            rows.extend(batch)
            background.extend(off)
            print(batch[0]["experiment"], flush=True)
    if args.reference_spectra:
        conditioned = [r for r in rows if r["source"] == "conditioned"]
        rows = [r for r in rows if r["source"] != "conditioned"]
        write_csv(args.out / "conditioned-scans.csv", conditioned)
        write_csv(
            args.out / "conditioned.csv",
            list(compare_starting_information(rows, conditioned)),
        )
    write_csv(args.out / "scans.csv", rows)
    write_csv(args.out / "summary.csv", list(summarize(rows, intervals=True)))
    write_csv(args.out / "background-scans.csv", background)
    write_csv(
        args.out / "background.csv",
        list(summarize(background, baseline="no_transient")),
    )


if __name__ == "__main__":
    main()
