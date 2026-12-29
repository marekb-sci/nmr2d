"""Withhold raw rows before detecting the quadrature convention and noise scale."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ablations.run import output_hashes, verify
from benchmarks.holdout import FOLDS
from benchmarks.robustness import fits, run
from benchmarks.snapshot import fingerprint
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest, write_csv
from nmr_tracks.reconstruct import fitted_signal
from nmr_tracks.validation import held_out_pairs

PATTERNS = ("interleaved", "block")


def groups(spectrum, pattern):
    """Cover existing observations once, keeping the original acquisition indices."""
    if pattern == "interleaved":
        yield from held_out_pairs(spectrum, FOLDS)
    elif pattern == "block":
        observed = np.flatnonzero(np.any(spectrum.signal, axis=1))
        yield from np.array_split(observed, FOLDS)
    else:
        raise ValueError(f"Unknown pattern {pattern}")


def masked_bytes(source, count, mask):
    """Keep the original header and zero all bytes of both rows for each pair."""
    words = np.frombuffer(source, dtype="V4").copy()
    pairs = words[512:].reshape(count, 2, -1)
    pairs[mask] = b"\0\0\0\0"
    return words.tobytes()


def partial_spectra(exp, pattern, folder):
    """Expose the complete spectrum only for defining the folds and scoring."""
    source = exp.path / "test.ft1"
    original = read_ft1(source, "auto", carriers=exp.carriers)
    raw = source.read_bytes()
    with TemporaryDirectory(dir=folder) as temp:
        file = Path(temp) / "masked.ft1"
        for fold, mask in enumerate(groups(original, pattern), 1):
            file.write_bytes(masked_bytes(raw, len(original.signal), mask))
            partial = read_ft1(file, "auto", carriers=exp.carriers)
            if np.any(partial.signal[mask]):
                raise ValueError("Nonzero masked pair")
            # Express the target in the inferred quadrature convention. Only
            # scoring sees the complete input. Sum errors in instrument units.
            reference = original
            if partial.mode != original.mode:
                reference = read_ft1(source, partial.mode, carriers=exp.carriers)
            target = reference.signal[mask] * reference.noise
            key = dict(
                experiment=exp.name,
                control=exp.control,
                fold=fold,
                withheld=len(mask),
                first=int(mask[0]),
                last=int(mask[-1]),
                mode=partial.mode,
                original_mode=original.mode,
                noise_ratio=partial.noise / original.noise,
                inputs=fingerprint(mask, partial.signal, partial.noise, target),
                energy=float(np.sum(abs(target) ** 2)),
            )
            yield key, partial, mask, target


def partial_fit(fit, partial, profile):
    """Keep hard onset failures visible and use the same fallback for all fits."""
    try:
        return fit(partial, profile), False
    except ValueError as exc:
        if (
            profile not in ("exponential", "cycle")
            or str(exc)
            != "Too little common displacement to infer the heating schedule"
        ):
            raise
        return fit(partial, "auto"), True


def evaluate(job):
    exp, fit, pattern, folder = job
    rows = []
    for key, partial, mask, target in partial_spectra(exp, pattern, folder):
        result, fallback = partial_fit(fit, partial, exp.profile)
        quality = list(fits.evidence(result))
        for policy, keep in fits.policies(quality).items():
            tracks = [r for r, ok in zip(quality, keep, strict=True) if ok]
            prediction = fitted_signal(result, tracks)[mask] * partial.noise
            rows.append(
                dict(
                    **key,
                    policy=policy,
                    fallback=fallback,
                    schedule=result.schedule.kind,
                    tracks=len(tracks),
                    error=float(np.sum(abs(target - prediction) ** 2)),
                )
            )
    return rows


def execute(args, pattern):
    fit = fits.chosen(args)
    cases = run.experiments(args.split)
    plan = run.design(fit, args.split, "raw", cases)
    plan.update(pattern=pattern, folds=FOLDS, script_sha256=digest(Path(__file__)))
    dest = args.root / "raw" / args.split / args.name / pattern
    if dest.exists():
        verify(dest)
        if json.loads((dest / "design.json").read_text()) != plan:
            raise ValueError(f"Different experiment at {dest}")
        print(f"Verified completed {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {dest} with {len(cases)} scans", flush=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / pattern
        folder.mkdir()
        (folder / "design.json").write_text(json.dumps(plan, indent=2) + "\n")
        rows = []
        jobs = [(e, fit, pattern, folder) for e in cases]
        with ProcessPoolExecutor(
            args.workers, mp_context=get_context("spawn"), initializer=run.worker
        ) as pool:
            for i, batch in enumerate(pool.map(evaluate, jobs), 1):
                rows.extend(batch)
                if i % 5 == 0 or i == len(cases):
                    print(f"  {i} / {len(cases)}", flush=True)
        write_csv(folder / "folds.csv", rows)
        (folder / "completed.json").write_text(
            json.dumps(output_hashes(folder), indent=2)
        )
        folder.rename(dest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--split", choices=run.SPLITS, default="development")
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--name", required=True)
    cli.add_argument("--pattern", action="append", choices=PATTERNS)
    fits.parameters(cli)
    args = cli.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name == "..":
        cli.error("Choose a single name for this configuration")
    if args.workers < 1:
        cli.error("Choose a positive worker count")
    for pattern in args.pattern or PATTERNS:
        execute(args, pattern)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
