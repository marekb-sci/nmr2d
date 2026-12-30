"""Whole-path hits on unconditioned, masked and reference-conditioned spectra."""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ablations.run import output_hashes, verify
from benchmarks import generate, synthetic, trajectories
from benchmarks.endpoints import match_tracks
from benchmarks.holdout import FOLDS
from benchmarks.retraining_report import pooled
from benchmarks.robustness import fits, run
from benchmarks.snapshot import fingerprint
from nmr_learning.calibration import load_calibration
from nmr_tracks.artifacts import digest, write_csv
from nmr_tracks.experiments import stable_path
from nmr_tracks.validation import held_out_pairs

PROTOCOLS = {"screen": (8112400, 1), "confirm": (8262000, 3), "anchored": (8436000, 3)}
MASKS = ("complete", "gaps", "fold")
REFERENCES = ("free", "list", "list-ft1")


def cases(study):
    """Keep the population seed fixed across masks or starting references."""
    if study in PROTOCOLS:
        start, repeats = PROTOCOLS[study]
        anchored = study == "anchored"
        for i, (exp, p) in enumerate(generate.catalog()):
            if anchored and exp.control:
                continue
            for j in range(repeats):
                for condition in REFERENCES if anchored else MASKS:
                    yield exp, p, start + repeats * i + j, condition
    else:
        for case in synthetic.conditions():
            if study == "stress" and not (
                case["curved"] and case["amplitude"] == "variable"
            ):
                continue
            offset = 9120000 if study == "stress" else 9270000
            yield dict(case, seed=case["seed"] + offset)


@cache
def controls():
    return {
        (e.protein, e.start): e.path / "test.ft1"
        for e, _ in generate.catalog()
        if e.control
    }


def references(exp, condition):
    """Use only the stationary measurement at the nominal starting temperature."""
    if condition not in ("list", "list-ft1"):
        return {}
    settings = dict(reference_list=stable_path(exp, exp.start))
    if condition == "list-ft1":
        settings["reference_ft1"] = controls()[exp.protein, exp.start]
    return settings


def calibrated(case):
    exp, p, seed, condition = case
    example = generate.simulate(
        p, seed, missing=condition == "gaps", **references(exp, condition)
    )
    s = example.spectrum
    axis = s.proton(np.arange(s.signal.shape[1]))
    cols = np.flatnonzero((axis >= 5.8) & (axis <= 11.5))
    signal = np.ascontiguousarray(s.signal[:, cols])
    s = replace(s, signal=signal, h_left=axis[cols[0]], h_offset=int(cols[0]))
    if condition == "fold":
        hidden = list(held_out_pairs(s, FOLDS))[seed % FOLDS]
        signal[hidden] = 0
    key = dict(
        experiment=exp.name,
        protein=p.protein,
        profile=exp.profile,
        seed=seed,
        condition=condition,
    )
    return s, example.truth, key


def sample(case):
    if isinstance(case, dict):
        example = trajectories.simulate(**case)
        geometry = "curved" if case["curved"] else "linear"
        key = dict(**case, condition=geometry + "-" + case["amplitude"])
        return example.spectrum, example, key
    return calibrated(case)


def counts(paths, heights, truth):
    left, right = match_tracks(truth.path, paths)
    expected = truth.height[left]
    error = heights[right] - expected
    rms = np.sqrt(np.mean(error**2, axis=1))
    joint = rms <= 0.1 * expected.mean(axis=1)
    return dict(
        true=len(truth.path),
        predicted=len(paths),
        hits=len(left),
        height_hits=int(joint.sum()),
    )


def evaluate(job):
    fit, case = job
    spectrum, truth, key = sample(case)
    key["inputs"] = fingerprint(spectrum.signal, truth.path, truth.height)
    result = fit(spectrum, key["profile"])
    quality = list(fits.evidence(result))
    paths, heights = result.coordinates(), result.heights()
    return [
        dict(**key, policy=policy, **counts(paths[keep], heights[keep], truth))
        for policy, keep in fits.policies(quality).items()
    ]


def group(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["policy"]].append(row)
    for (condition, policy), scans in groups.items():
        yield dict(condition=condition, policy=policy, **pooled(scans))


def execute(args):
    fit = fits.chosen(args)
    study = args.study
    dest = args.root / "simulation" / args.name / study
    samples = list(cases(study))
    sources = [
        *run.prediction_sources(),
        Path(__file__),
        Path("benchmarks/trajectories.py"),
        Path("benchmarks/synthetic.py"),
        Path("benchmarks/endpoints.py"),
    ]
    c = load_calibration()
    plan = dict(
        study=study,
        cases=len(samples),
        settings=fit.settings(),
        inputs=c.metadata("standalone") if study in PROTOCOLS else None,
        code={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sources},
    )
    if study == "anchored":
        paths = {
            path
            for exp, _, _, condition in samples
            for path in references(exp, condition).values()
        }
        plan["references"] = {str(path): digest(path) for path in sorted(paths)}
    if dest.exists():
        verify(dest)
        if json.loads((dest / "design.json").read_text()) != plan:
            raise ValueError(f"Different experiment at {dest}")
        print(f"Verified completed {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(fit, case) for case in samples]
    print(f"Evaluating {dest} with {len(jobs)} spectra", flush=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / study
        folder.mkdir()
        (folder / "design.json").write_text(json.dumps(plan, indent=2) + "\n")
        rows = []
        with ProcessPoolExecutor(
            args.workers, mp_context=get_context("spawn"), initializer=run.worker
        ) as pool:
            for i, batch in enumerate(pool.map(evaluate, jobs), 1):
                rows.extend(batch)
                if i % 20 == 0 or i == len(jobs):
                    print(f"  {i} / {len(jobs)}", flush=True)
        write_csv(folder / "scores.csv", rows)
        write_csv(folder / "pooled.csv", list(group(rows)))
        (folder / "completed.json").write_text(
            json.dumps(output_hashes(folder), indent=2)
        )
        folder.rename(dest)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--study", choices=(*PROTOCOLS, "stress", "voigt"), required=True)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--name", required=True)
    fits.parameters(cli)
    args = cli.parse_args(argv)
    if not args.name or Path(args.name).name != args.name or args.name == "..":
        cli.error("Choose a single name for this configuration")
    if args.workers < 1:
        cli.error("Choose a positive worker count")
    execute(args)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
