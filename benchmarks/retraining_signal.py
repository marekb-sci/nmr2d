"""Test withheld signal in secondary fits and diagnose losses at the score cutoff."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ablations import run
from benchmarks import retraining
from benchmarks.holdout import FOLDS
from benchmarks.retraining import checkpoint
from nmr_learning.calibration import load_calibration
from nmr_tracks import estimate, read_ft1
from nmr_tracks.artifacts import digest, output_directory, read_csv, write_csv
from nmr_tracks.estimator import CURVE_THRESHOLD
from nmr_tracks.neural import detect
from nmr_tracks.prediction import select_tracks
from nmr_tracks.reconstruct import fitted_signal
from nmr_tracks.spectrum import calibrate
from nmr_tracks.temperature import infer_schedule
from nmr_tracks.validation import held_out_pairs


def proposals(s, profile, detector):
    schedule = infer_schedule(s.signal, profile)
    corrected = replace(s, signal=calibrate(s.signal).apply(s.signal))
    seeds, _ = detect(corrected, schedule, detector, CURVE_THRESHOLD)
    return len(seeds)


def diagnose(exp, s, detector, temporal, reference):
    """Keep the original fit. Rescore predictions before the final confidence filter."""
    h = s.proton(np.arange(s.signal.shape[1]))
    complete = proposals(s, exp.profile, detector)
    for i, mask in enumerate(held_out_pairs(s, FOLDS), 1):
        signal = s.signal.copy()
        signal[mask] = 0
        fit = estimate(
            replace(s, signal=signal),
            exp.profile,
            weights=detector,
            trajectory_weights=temporal,
        )
        selected = select_tracks(fit, run.CUTOFF)
        all_fitted = select_tracks(fit, 0)
        first, _ = detect(fit.spectrum, fit.schedule, detector, CURVE_THRESHOLD)
        target = s.signal[mask]
        error = abs(fitted_signal(fit, selected)[mask] - target) ** 2
        all_error = abs(fitted_signal(fit, all_fitted)[mask] - target) ** 2
        saved = reference[exp.name, i]
        if (
            len(selected) != int(saved["tracks"])
            or not np.isclose(error.sum(), float(saved["error"]), rtol=1e-10)
            or not np.isclose(
                np.sum(abs(target) ** 2), float(saved["energy"]), rtol=1e-10
            )
        ):
            raise ValueError(f"Different held-out fit at {exp.name} fold {i}")
        yield dict(
            experiment=exp.name,
            fold=i,
            complete_proposals=complete,
            masked_proposals=len(first),
            fitted=len(all_fitted),
            retained=len(selected),
            energy=saved["energy"],
            error=saved["error"],
            all_error=all_error.sum(),
            below_7_5=error[:, h < 7.5].sum(),
            from_7_5_to_8_5=error[:, (h >= 7.5) & (h < 8.5)].sum(),
            above_8_5=error[:, h >= 8.5].sum(),
        )


def scan(job):
    import torch

    torch.set_num_threads(1)
    exp, detector, temporal, reference = job
    spectrum = read_ft1(exp.path / "test.ft1", "auto", carriers=exp.carriers)
    return list(diagnose(exp, spectrum, detector, temporal, reference))


def score_filter(args, calibration):
    """Repeat the two detector fits with the previous temporal weights fixed."""
    cases, files = run.inputs("signal")
    temporal = checkpoint(args.previous / "temporal", "temporal")
    jobs = []
    labels = []
    for model, folder, config in (
        ("previous", args.previous, None),
        ("new-detector", args.trained / "detector", calibration),
    ):
        detector = checkpoint(folder, "detector", config)
        source = args.root / "signal" / model
        run.verify(source)
        plan = json.loads((source / "design.json").read_text())
        expected = dict(detector=digest(detector), temporal=digest(temporal))
        if plan["inputs"] != files or plan["settings"]["checkpoints"] != expected:
            raise ValueError(f"Different weights or spectra for {model}")
        reference = {
            (r["experiment"], int(r["fold"])): r
            for r in read_csv(source / "scores.csv")
        }
        for exp in cases:
            jobs.append((exp, detector, temporal, reference))
            labels.append(model)
    out = args.root / "filter"
    output_directory(out)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for name, result in zip(labels, pool.map(scan, jobs), strict=True):
            rows.extend(dict(model=name, **row) for row in result)
            if len(rows) % 50 == 0:
                print(f"{len(rows)} / {FOLDS * len(jobs)} folds", flush=True)
    write_csv(out / "detector-filter.csv", rows)


def additional_fits(args, calibration):
    """Use the primary study's refitting and input checks for the other predictors."""
    root = args.root / "signal"
    root.mkdir(exist_ok=True, parents=True)
    for model in retraining.models_for("measured"):
        if model in retraining.models_for("signal"):
            continue
        dest = root / model
        if dest.exists():
            raise ValueError(f"Results already exist at {dest}")
        print(f"Evaluating {model} on withheld signal", flush=True)
        with TemporaryDirectory(dir=root) as temp:
            folder = Path(temp) / model
            output_directory(folder)
            retraining.run_model(args, model, "signal", folder, calibration)
            folder.rename(dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--only", choices=("fits", "filter"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--previous", type=Path, default=Path("learning"))
    parser.add_argument("--trained", type=Path, default=Path("runs/training/hsqc-v1"))
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Use a positive worker count")
    calibration = load_calibration(args.calibration)
    if args.only != "filter":
        additional_fits(args, calibration)
    if args.only != "fits":
        score_filter(args, calibration)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
