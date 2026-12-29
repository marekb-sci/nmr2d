"""Audit temporal inputs with a frozen detector and cache matched synthetic windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.fidelity import CHECKS, catalog, summarize
from benchmarks.generate import simulate
from nmr_learning.calibration import load_calibration
from nmr_learning.sequence import CHANNELS, N_SCALE, RADIUS, X_SCALE
from nmr_learning.sequence_data import SeriesSimulator
from nmr_learning.stream import scene
from nmr_learning.windows import select_peaks, temporal_windows
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest, output_directory, write_csv
from nmr_tracks.estimator import coarse_detections
from nmr_tracks.experiments import stable_lists
from nmr_tracks.fit import Model
from nmr_tracks.neural import temporal_inputs
from nmr_tracks.pairing import assign
from nmr_tracks.spectrum import calibrate
from nmr_tracks.temperature import infer_schedule


def extract(spectrum, kind, weights):
    """Run the same first fit and moving-window extraction as curved inference."""
    schedule = infer_schedule(spectrum.signal, kind)
    corrected = calibrate(spectrum.signal).apply(spectrum.signal)
    model = Model(replace(spectrum, signal=corrected), schedule)
    peaks, residual = coarse_detections(model, weights)
    inputs, position, scale = temporal_inputs(model, peaks, residual)
    paths = np.stack(
        (spectrum.proton(position[:, 0]), spectrum.nitrogen(position[:, 1])), -1
    )
    return inputs.numpy(), paths, scale, schedule.fraction


def matched(example, weights):
    """Freeze identities at the first pair and exclude ambiguous synthetic labels."""
    s, pop = example.spectrum, example.truth
    axis = s.proton(np.arange(s.signal.shape[1]))
    columns = np.flatnonzero((axis >= 5.8) & (axis <= 11.5))
    window = replace(
        s,
        signal=np.ascontiguousarray(s.signal[:, columns]),
        h_left=axis[columns[0]],
        h_offset=int(columns[0]),
    )
    kind = pop.protocol.profile
    inputs, paths, scales, fraction = extract(
        window, "linear" if kind == "control" else kind, weights
    )
    assignments = assign(paths[:, 0], dict(enumerate(pop.path[:, 0])))
    truth = np.array(
        [i for i, match in assignments.items() if not match.ambiguous], dtype=int
    )
    candidate = np.array([assignments[i].index for i in truth], dtype=int)
    offset = pop.path[truth] - paths[candidate]
    rms = np.sqrt(np.mean(offset**2, axis=1))
    # Guard against swaps when two paths meet. Keep failures in the audit.
    good = (rms[:, 0] <= 0.02) & (rms[:, 1] <= 0.15)
    stats = dict(
        peaks=len(pop.path),
        candidates=len(paths),
        assigned=len(assignments),
        ambiguous=len(assignments) - len(truth),
        rejected=int((~good).sum()),
        kept=int(good.sum()),
    )
    truth, candidate = truth[good], candidate[good]
    correction = offset[good] / [-s.h_step * X_SCALE, N_SCALE]
    height = np.log(pop.height[truth] / scales[candidate, None])
    targets = np.concatenate((correction, height[..., None]), -1).transpose(0, 2, 1)
    return dict(
        inputs=inputs[candidate],
        targets=targets.astype(np.float32),
        candidate=candidate,
        peak=truth,
        named=pop.named[truth],
        coarse_ppm=paths[candidate],
        scale=scales[candidate],
        h_step=s.h_step,
        fraction=pop.fraction,
        estimated=fraction,
    ), stats


def target_stats(target, prefix):
    """Compare online and fitted candidate errors for the very same peaks."""
    dx, dn, log_height = target.transpose(1, 0, 2)
    return {
        prefix + "_x_rms": np.median(np.sqrt(np.mean(dx**2, axis=1)) * X_SCALE),
        prefix + "_n_rms_ppm": np.median(np.sqrt(np.mean(dn**2, axis=1)) * N_SCALE),
        prefix + "_scale_error": np.median(abs(np.log(np.exp(log_height).mean(1)))),
    }


def half_rise(fraction):
    return np.argmax(fraction >= 0.5) / (len(fraction) - 1)


def window_stats(inputs):
    """Measure actual 39-channel examples after interpolation and demodulation."""
    if not len(inputs):
        raise ValueError("No matching temporal candidates")
    values = np.sinh(inputs[:, : 2 * CHANNELS])
    z = values[:, :CHANNELS] + 1j * values[:, CHANNELS:]
    valid = inputs[:, -3].astype(bool)
    scale = np.exp(inputs[:, -1, 0] * 4)
    center = abs(z[:, RADIUS])
    center[~valid] = np.nan
    q = center.shape[1] // 4
    ratio = np.nanmedian(center[:, -q:], axis=1) / np.nanmedian(center[:, :q], axis=1)
    rms = np.sqrt(np.sum(abs(z) ** 2, axis=2) / valid.sum(1, keepdims=True))
    central = rms[:, RADIUS]
    wings = rms[:, [0, 1, -2, -1]].mean(1)
    shoulder = rms[:, [RADIUS - 2, RADIUS + 2]].mean(1)
    imag = np.sqrt(np.sum(z[:, RADIUS].imag ** 2, axis=1) / valid.sum(1))
    # Lag-one coherence at the two edges, away from the nominal center.
    a = z[:, [0, 1, -3, -2]]
    b = z[:, [1, 2, -2, -1]]
    corr = np.sum((a * b.conj()).real, axis=(1, 2)) / np.sqrt(
        np.sum(abs(a) ** 2, axis=(1, 2)) * np.sum(abs(b) ** 2, axis=(1, 2))
    )

    def median(x):
        return float(np.nanmedian(x))

    return dict(
        windows=len(z),
        scale=median(scale),
        center=median(central),
        late_early=median(ratio),
        edge=median(wings / central),
        shoulder=median(shoulder / central),
        imaginary=median(imag / central),
        edge_lag1=median(corr),
        gapped=float(np.mean(~valid.all(1))),
    )


def run(job):
    index, exp, p, weights, repeats, cache = job
    torch.set_num_threads(1)
    measured = read_ft1(exp.path, p.mode, carriers=exp.carriers)
    data, paths, _, estimate = extract(measured, exp.profile, weights)
    links = assign(paths[:, 0], stable_lists(exp)[exp.start])
    indices = [m.index for m in links.values() if not m.ambiguous]
    info = dict(
        experiment=exp.name, split="check" if exp.name in CHECKS else "development"
    )
    rows = [dict(**info, source="measured", seed="", **window_stats(data[indices]))]
    counts = []
    for j in range(repeats):
        seed = 591300 + 10000 * index + j
        example = simulate(p, seed)
        fitted, stats = matched(example, weights)
        if cache:
            np.savez_compressed(cache / f"synthetic-{seed}.npz", **fitted)
        # Replay the same peaks, receiver and noise as the exact fit.
        rng = np.random.default_rng(seed)
        policy = p.calibration.training
        scan = scene(p, rng, "cpu", "curved", "variable", policy.gap_probability)
        indices = select_peaks(scan.pop, policy.candidates_per_scan, rng)
        named = fitted["peak"][fitted["named"]]
        batch = temporal_windows(scan, np.r_[indices, named], rng, "variable")
        online = batch.inputs.numpy()
        stats.update(target_stats(batch.targets[len(indices) :].numpy(), "online"))
        stats.update(target_stats(fitted["targets"][fitted["named"]], "fitted"))
        counts.append(
            dict(
                **info,
                seed=seed,
                named=len(named),
                **stats,
                measured_half_rise=half_rise(estimate) if not exp.control else "",
                simulated_half_rise=half_rise(fitted["estimated"])
                if not exp.control
                else "",
                true_half_rise=half_rise(fitted["fraction"]) if not exp.control else "",
            )
        )
        old = SeriesSimulator("cpu", seed, simulation="legacy").sample(64, p.pairs)
        for name, inputs in (
            ("legacy", old.inputs.numpy()),
            ("calibrated", online[: len(indices)]),
            ("listed", online[len(indices) :]),
            ("fitted", fitted["inputs"][fitted["named"]]),
        ):
            rows.append(dict(**info, source=name, seed=seed, **window_stats(inputs)))
    return rows, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("learning/detector.npz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--split", choices=("development", "check", "all"), default="all"
    )
    parser.add_argument(
        "--cache", action="store_true", help="save matched synthetic examples only"
    )
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args(argv)
    if min(args.workers, args.repeats) < 1:
        parser.error("Use positive repeat and worker counts")
    calibration = load_calibration(args.calibration)
    output_directory(args.out)
    calibration.archive(args.out)
    cache = args.out / "windows" if args.cache else None
    if cache:
        cache.mkdir()
    jobs = [
        (i, exp, p, args.weights, args.repeats, cache)
        for i, (exp, p) in enumerate(catalog(calibration))
        if args.split == "all" or (exp.name in CHECKS) == (args.split == "check")
    ]
    rows, counts = [], []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for batch, audit in pool.map(run, jobs):
            rows.extend(batch)
            counts.extend(audit)
            print(batch[0]["experiment"], flush=True)
    write_csv(args.out / "windows.csv", rows)
    write_csv(args.out / "summary.csv", list(summarize(rows)))
    write_csv(args.out / "matching.csv", counts)
    (args.out / "detector.sha256").write_text(digest(args.weights) + "\n")


if __name__ == "__main__":
    main()
