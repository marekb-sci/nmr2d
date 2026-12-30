"""Fit FT1s without lists. Keep fixed predictions separate from label scoring."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ablations.run import CATALOGS, output_hashes, verify
from benchmarks.fidelity import CHECKS
from benchmarks.holdout import FOLDS
from benchmarks.robustness import fits
from benchmarks.snapshot import fingerprint
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest, write_csv
from nmr_tracks.experiments import read_catalog
from nmr_tracks.prediction import scan_from_result
from nmr_tracks.reconstruct import fitted_signal
from nmr_tracks.validation import held_out_pairs

DEFAULT = Path("runs/improvement")
SPLITS = ("development", "check")


def experiments(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}")
    return [
        e
        for catalog in CATALOGS
        for e in read_catalog(catalog)
        if (e.name in CHECKS) == (split == "check")
    ]


def prediction_sources():
    yield from sorted(Path("nmr_tracks").glob("*.py"))
    for name in ("__init__", "features", "matching", "network", "sequence"):
        yield Path("nmr_learning") / f"{name}.py"
    yield Path("benchmarks/robustness/fits.py")
    yield Path("benchmarks/robustness/ramps.py")


def design(fit, split, task, cases):
    inputs = {e.name: digest(e.path / "test.ft1") for e in cases}
    sources = [*prediction_sources(), Path(__file__), Path("benchmarks/holdout.py")]
    return dict(
        split=split,
        task=task,
        settings=fit.settings(),
        inputs=inputs,
        catalogs={c: digest(Path(c)) for c in CATALOGS},
        code={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sources},
    )


def observed(exp, spectrum, fit, folder):
    result = fit(spectrum, exp.profile)
    scan = scan_from_result(
        result,
        exp.path / "test.ft1",
        experiment=exp,
        carriers=exp.carriers,
        confidence=0,
    )
    quality = list(fits.evidence(result))
    if len(quality) != len(scan.tracks):
        raise ValueError("Unfiltered scan is missing fitted candidates")
    record = dict(meta=scan.meta, tracks=scan.tracks, evidence=quality)
    path = folder / f"{exp.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, allow_nan=False))


def hidden(exp, spectrum, fit):
    """Refit each fold once. Only the choice of retained tracks varies within it."""
    for fold, mask in enumerate(held_out_pairs(spectrum, FOLDS), 1):
        signal = spectrum.signal.copy()
        signal[mask] = 0
        result = fit(replace(spectrum, signal=signal), exp.profile)
        quality = list(fits.evidence(result))
        target = spectrum.signal[mask]
        reference = dict(
            experiment=exp.name,
            control=exp.control,
            fold=fold,
            withheld=len(mask),
            inputs=fingerprint(mask, signal, target),
            energy=float(np.sum(abs(target) ** 2)),
        )
        for policy, keep in fits.policies(quality).items():
            tracks = [t for t, ok in zip(quality, keep, strict=True) if ok]
            prediction = fitted_signal(result, tracks)[mask]
            yield dict(
                **reference,
                policy=policy,
                fitted=len(quality),
                tracks=len(tracks),
                error=float(np.sum(abs(prediction - target) ** 2)),
            )


def worker():
    import torch

    torch.set_num_threads(1)


def scan(job):
    exp, task, fit, folder = job
    spectrum = read_ft1(exp.path / "test.ft1", "auto", carriers=exp.carriers)
    if task == "observed":
        observed(exp, spectrum, fit, folder)
        return []
    return list(hidden(exp, spectrum, fit))


def execute(args, task):
    fit = fits.chosen(args)
    cases = experiments(args.split)
    dest = args.root / args.split / args.name / task
    plan = design(fit, args.split, task, cases)
    if dest.exists():
        verify(dest)
        if json.loads((dest / "design.json").read_text()) != plan:
            raise ValueError(f"Different experiment at {dest}")
        print(f"Verified completed {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {dest} with {len(cases)} scans", flush=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / task
        folder.mkdir()
        (folder / "design.json").write_text(json.dumps(plan, indent=2) + "\n")
        jobs = [(e, task, fit, folder) for e in cases]
        rows = []
        with ProcessPoolExecutor(
            args.workers, mp_context=get_context("spawn"), initializer=worker
        ) as pool:
            for i, batch in enumerate(pool.map(scan, jobs), 1):
                rows.extend(batch)
                if i % 5 == 0 or i == len(cases):
                    print(f"  {i} / {len(cases)}", flush=True)
        if task == "hidden":
            write_csv(folder / "folds.csv", rows)
        (folder / "completed.json").write_text(
            json.dumps(output_hashes(folder), indent=2)
        )
        folder.rename(dest)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT)
    cli.add_argument("--split", choices=SPLITS, default="development")
    cli.add_argument("--task", choices=("observed", "hidden"), action="append")
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--name", required=True)
    fits.parameters(cli)
    args = cli.parse_args(argv)
    if not args.name or Path(args.name).name != args.name or args.name == "..":
        cli.error("Choose a single name for this configuration")
    if args.workers < 1:
        cli.error("Choose a positive worker count")
    for task in args.task or ("observed", "hidden"):
        execute(args, task)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
