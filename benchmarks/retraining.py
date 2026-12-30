"""Compare saved checkpoints on identical measured and synthetic inputs."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import evaluate
import pair
import predict
from ablations import design, run
from benchmarks import generate, historical, synthetic
from benchmarks.snapshot import fingerprint
from nmr_learning.calibration import load_calibration
from nmr_learning.metrics import Example, score
from nmr_tracks import estimate
from nmr_tracks.artifacts import digest, output_directory, write_csv
from nmr_tracks.prediction import checkpoint_hashes, estimator_options

# The primary comparison uses the full curved predictor and variable heights.
# Crossing the two components isolates their contributions after signal fitting.
MODELS = {
    #                         new detector, new temporal, predictor
    "previous": (False, False, design.CURVED),
    "new-detector": (True, False, design.CURVED),
    "new-temporal": (False, True, design.CURVED),
    "calibrated": (True, True, design.CURVED),
    "previous-linear": (False, False, design.LINEAR),
    "calibrated-linear": (True, False, design.LINEAR),
    "previous-direct": (False, False, replace(design.CURVED, optimization="off")),
    "calibrated-direct": (True, True, replace(design.CURVED, optimization="off")),
}
DATASETS = ("measured", "signal", "synthetic", "full", "networks")
PRIMARY = ("previous", "calibrated")


def models_for(dataset):
    if dataset == "measured":
        return tuple(MODELS)
    if dataset == "networks":
        return PRIMARY
    return tuple(name for name, (_, _, fit) in MODELS.items() if fit == design.CURVED)


def checkpoint(folder, network, calibration=None):
    """Check original or newly downloaded artifacts before using a checkpoint."""
    weights = folder / ("detector.npz" if network == "detector" else "trajectory.npz")
    manifest = (folder / "SHA256SUMS").read_text().splitlines()
    report = json.loads((folder / "metrics.json").read_text())
    files = [weights, folder / "metrics.json", folder / "history.csv"]
    if calibration is not None:
        files += [folder / "calibration.toml", folder / "source.zip", folder / "run.py"]
        if (
            report.get("network") != network
            or report.get("simulation") != "calibrated"
            or report.get("calibration", {}).get("sha256") != calibration.sha256
            or digest(folder / "calibration.toml") != calibration.sha256
        ):
            raise ValueError(f"Different training calibration in {folder}")
    for path in files:
        if f"{digest(path)}  {path.name}" not in manifest:
            raise ValueError(f"Unverified checkpoint artifact {path}")
    return weights


def prediction(model, args, calibration, folder):
    use_detector, use_temporal, fit = MODELS[model]
    detector = checkpoint(
        args.trained / "detector" if use_detector else args.previous,
        "detector",
        calibration if use_detector else None,
    )
    flags = [*fit.flags(), "--weights", str(detector)]
    if fit.temporal:
        temporal = checkpoint(
            (args.trained if use_temporal else args.previous) / "temporal",
            "temporal",
            calibration if use_temporal else None,
        )
        flags += ["--trajectory-weights", str(temporal)]
    for catalog in run.CATALOGS:
        flags += ["--catalog", catalog]
    flags += ["--confidence", str(run.CUTOFF), "--workers", str(args.workers)]
    cli = predict.parser().parse_args([*flags, "--out", str(folder / "raw")])
    options = estimator_options(cli)
    settings = dict(
        fit=asdict(fit), flags=flags, checkpoints=checkpoint_hashes(options)
    )
    return cli, options, settings


def full_cases(calibration):
    """Fresh, unconditional finite FIDs. Keep each complete and masked draw paired."""
    for i, (exp, p) in enumerate(generate.catalog(calibration)):
        for replicate in range(2):
            seed = 7241000 + 2 * i + replicate
            for missing in (False, True):
                yield exp, p, seed, missing


def full_scan(case, options):
    exp, p, seed, missing = case
    example = generate.simulate(p, seed, missing=missing)
    s = example.spectrum
    h = s.proton(np.arange(s.signal.shape[1]))
    cols = np.flatnonzero((h >= 5.8) & (h <= 11.5))
    cropped = replace(
        s,
        signal=np.ascontiguousarray(s.signal[:, cols]),
        h_left=h[cols[0]],
        h_offset=int(cols[0]),
    )
    result = estimate(cropped, exp.profile, **options)
    truth = example.truth
    return dict(
        experiment=exp.name,
        seed=seed,
        missing=missing,
        control=exp.control,
        inputs=fingerprint(cropped.signal, truth.path, truth.height),
        **synthetic.assess(truth, result, run.CUTOFF),
    )


def test_stream(detector, threshold, temporal, workers, simulation, calibration):
    """Hash the actual projected inputs as the networks see each held-out batch."""
    detector_worker, temporal_worker = workers
    inputs = hashlib.sha256()

    def record(module, arguments):
        x = arguments[0]
        inputs.update(str((x.shape, x.dtype)).encode())
        inputs.update(x.contiguous().numpy())

    detector_args, temporal_args = {}, {}
    if simulation != "archived":
        scenario = dict(simulation=simulation, amplitude="variable")
        if simulation == "calibrated":
            scenario["calibration"] = calibration
        detector_args = dict(trajectory="linear", **scenario)
        temporal_args = dict(trajectory="curved", **scenario)
    with detector.register_forward_pre_hook(record):
        examples = detector_worker.evaluate(
            detector, 15023, 32, 32, "cpu", **detector_args
        )
    with temporal.register_forward_pre_hook(record):
        errors = temporal_worker.evaluate(
            temporal, "cpu", 29453, 32, 128, **temporal_args
        )
    # Keep the original data stream, but use the same matcher in every test.
    # The archived worker used the default H step without storing it.
    if simulation == "archived":
        examples = [Example(**vars(sample)) for sample in examples]
    selected = score(examples, threshold)
    return dict(
        simulation=simulation,
        matching=selected["matching"],
        inputs=inputs.hexdigest(),
        spectra=selected["spectra"],
        true=selected["true"],
        predicted=selected["predicted"],
        hits=selected["hits"],
        threshold=threshold,
        precision=selected["precision"],
        recall=selected["recall"],
        f1=selected["f1"],
        fixed_threshold_f1=score(examples, 0.52)["f1"],
        **temporal_worker.summary(errors),
    )


def network_scores(options, calibration, previous, work):
    """Compare checkpoints on the original, legacy and calibrated CPU streams."""
    import torch

    from nmr_learning import train, train_sequence
    from nmr_learning.network import load_detector
    from nmr_learning.sequence import load

    torch.set_num_threads(1)
    detector, threshold = load_detector(options["weights"])
    temporal = load(options["trajectory_weights"])
    with historical.original_workers(previous, work) as workers:
        yield test_stream(detector, threshold, temporal, workers, "archived", None)
    for simulation in ("legacy", "calibrated"):
        yield test_stream(
            detector,
            threshold,
            temporal,
            (train, train_sequence),
            simulation,
            calibration,
        )


def run_model(args, model, dataset, folder, calibration):
    cli, options, settings = prediction(model, args, calibration, folder)
    if dataset in ("measured", "signal", "synthetic"):
        cases, files = run.inputs(dataset)
    elif dataset == "full":
        cases = list(full_cases(calibration))
        files = {
            path: digest(Path(path))
            for path in (*run.CATALOGS, "docs/results/inputs.csv")
        }
    else:
        cases = ["archived", "legacy", "calibrated"]
        files = {"historical": historical.INVENTORY}
    plan = dict(
        dataset=dataset,
        model=model,
        settings=settings,
        inputs=files,
        cases=len(cases),
        calibration=calibration.sha256,
        code={str(p): digest(p) for p in sources()},
    )
    (folder / "design.json").write_text(json.dumps(plan, indent=2) + "\n")
    if dataset == "measured":
        predict.run(cli)
        pair.run(folder / "raw", folder / "paired")
        evaluate.run(folder / "paired", folder / "evaluation")
    elif dataset == "networks":
        scores = network_scores(options, calibration, args.previous, folder)
        write_csv(folder / "scores.csv", list(scores))
    elif dataset == "full":
        work = partial(full_scan, options=options)
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            rows = []
            for row in pool.map(work, cases):
                rows.append(row)
                if len(rows) % 20 == 0:
                    print(f"  {len(rows)} / {len(cases)} scans", flush=True)
        write_csv(folder / "scores.csv", rows)
    else:
        run.run_cases(dataset, cases, options, folder, args.workers)
    (folder / "completed.json").write_text(
        json.dumps(run.output_hashes(folder), indent=2) + "\n"
    )


def sources():
    for name in ("predict.py", "pair.py", "evaluate.py", "nmr_tracks/gb1.sha256"):
        yield Path(name)
    for folder in ("nmr_tracks", "nmr_learning"):
        yield from sorted(Path(folder).glob("*.py"))
    for name in ("design", "run"):
        yield Path("ablations", name + ".py")
    for name in (
        "retraining",
        "historical",
        "experimental",
        "generate",
        "conditioning",
        "synthetic",
        "endpoints",
        "trajectories",
        "holdout",
        "snapshot",
    ):
        yield Path("benchmarks", name + ".py")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--trained", type=Path, default=Path("runs/training/hsqc-v1"))
    cli.add_argument("--previous", type=Path, default=Path("learning"))
    cli.add_argument("--calibration", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--model", choices=MODELS, action="append")
    cli.add_argument("--dataset", choices=DATASETS, action="append")
    args = cli.parse_args(argv)
    if args.workers < 1:
        cli.error("Use a positive worker count")
    calibration = load_calibration(args.calibration)
    for model in args.model or MODELS:
        for dataset in args.dataset or DATASETS:
            if model not in models_for(dataset):
                if args.dataset and args.model:
                    cli.error(f"{model} has no {dataset} comparison")
                continue
            dest = args.out / dataset / model
            if dest.exists():
                raise ValueError(f"Results already exist at {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"Evaluating {model} on {dataset}", flush=True)
            with TemporaryDirectory(dir=dest.parent) as temp:
                folder = Path(temp) / model
                output_directory(folder)
                run_model(args, model, dataset, folder, calibration)
                folder.rename(dest)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
