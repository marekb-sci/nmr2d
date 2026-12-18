"""Run one study on the public workflow, known paths, or omitted FT1 pairs."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate
import pair
import predict
from benchmarks import holdout, synthetic
from benchmarks.trajectories import simulate
from nmr_tracks import estimate, read_ft1
from nmr_tracks.artifacts import digest, output_directory, write_csv
from nmr_tracks.experiments import (
    GB1_CARRIERS,
    is_calibrated_gb1,
    read_catalog,
    stable_paths,
)
from nmr_tracks.prediction import checkpoint_hashes, estimator_options

from .design import models
from .training import jobs

CATALOGS = ("experiments.csv", "gb1.csv")
CUTOFF = 0.5


def inputs(dataset):
    if dataset == "synthetic":
        return list(synthetic.conditions()), {}
    scans = [exp for catalog in CATALOGS for exp in read_catalog(catalog)]
    files = [Path(p) for p in CATALOGS]
    for scan in scans:
        files.append(scan.path / "test.ft1")
        if dataset == "measured":
            files.extend(stable_paths(scan).values())
    return scans, {str(p): digest(p) for p in dict.fromkeys(files)}


def command(fit, trained, replicate, workers):
    flags = fit.flags()
    for flag, job in jobs(fit, replicate).items():
        if trained is None:
            raise ValueError(f"{job.name} needs a matched checkpoint under --trained")
        flags.extend([flag, str(job.checkpoint(trained))])
    for catalog in CATALOGS:
        flags.extend(["--catalog", catalog])
    flags.extend(["--confidence", str(CUTOFF), "--workers", str(workers)])
    return flags


def simulate_scan(case, options):
    example = simulate(**case)
    result = estimate(example.spectrum, case["profile"], **options)
    return [dict(**case, **synthetic.assess(example, result, CUTOFF))]


def hide_signal(exp, options):
    path = exp.path / "test.ft1"
    carriers = GB1_CARRIERS if is_calibrated_gb1(path) else None
    scan = read_ft1(path, "auto", carriers=carriers)
    return [
        dict(experiment=exp.name, control=exp.control, **fold)
        for fold in holdout.holdout(scan, exp.profile, options)
    ]


def run_cases(dataset, cases, options, folder, workers):
    function = simulate_scan if dataset == "synthetic" else hide_signal
    work = partial(function, options=options)
    rows = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for i, batch in enumerate(pool.map(work, cases), 1):
            rows.extend(batch)
            if i % 20 == 0 or i == len(cases):
                print(f"  {i} / {len(cases)} scans", flush=True)
    write_csv(folder / "scores.csv", rows)


def output_hashes(folder):
    """Include every stage, including any saved assignments used in a replay."""
    return {
        str(p.relative_to(folder)): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "completed.json"
    }


def verify(folder):
    record = json.loads((folder / "completed.json").read_text())
    if record != output_hashes(folder):
        raise ValueError(f"Changed or incomplete results in {folder}")


def run(pairs, dataset, root, *, workers=1, trained=None, replicate=0, resume=False):
    """Reuse complete models only when the design, inputs, code and weights agree."""
    if workers < 1:
        raise ValueError("Workers must be positive")
    cases, files = inputs(dataset)
    settings = {}
    for name, fit in models(pairs).items():
        flags = command(fit, trained, replicate, workers)
        args = predict.parser().parse_args([*flags, "--out", str(root / name / "raw")])
        settings[name] = dict(
            fit=asdict(fit),
            flags=flags,
            checkpoints=checkpoint_hashes(estimator_options(args)),
        )

    code = [Path(p) for p in ("predict.py", "pair.py", "evaluate.py")]
    for package in ("nmr_tracks", "nmr_learning"):
        code.extend(sorted(Path(package).glob("*.py")))
    code.append(Path("nmr_tracks/gb1.sha256"))
    code.extend(
        Path("benchmarks", f"{p}.py")
        for p in ("endpoints", "trajectories", "synthetic", "holdout")
    )
    code.extend(Path("ablations", f"{p}.py") for p in ("design", "run", "training"))
    plan = dict(
        dataset=dataset,
        comparisons=pairs,
        models=settings,
        inputs=files,
        cases=len(cases),
        code={str(p): digest(p) for p in code},
    )
    manifest = root / "study.json"
    if resume:
        if plan != json.loads(manifest.read_text()):
            raise ValueError(f"Different study settings or inputs in {manifest}")
    else:
        output_directory(root)
        manifest.write_text(json.dumps(plan, indent=2) + "\n")

    for name, model in settings.items():
        destination = root / name
        if resume and destination.is_dir():
            verify(destination)
            print(f"Using completed {name}", flush=True)
            continue
        print(f"Running {name} on {len(cases)} {dataset} scans", flush=True)
        with TemporaryDirectory(dir=root) as work:
            folder = Path(work) / name
            folder.mkdir()
            args = predict.parser().parse_args(
                [*model["flags"], "--out", str(folder / "raw")]
            )
            if dataset == "measured":
                predict.run(args)
                pair.run(folder / "raw", folder / "paired")
                evaluate.run(folder / "paired", folder / "evaluation")
            else:
                run_cases(dataset, cases, estimator_options(args), folder, workers)
            (folder / "completed.json").write_text(
                json.dumps(output_hashes(folder), indent=2) + "\n"
            )
            folder.rename(destination)
    return plan
