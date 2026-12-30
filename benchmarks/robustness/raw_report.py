"""Report the paired sensitivity to preprocessing and to contiguous gaps."""

import argparse
from collections import defaultdict
from dataclasses import replace
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.holdout import FOLDS
from benchmarks.robustness import raw_masks, report, resample, run, score
from nmr_tracks.artifacts import output_directory, read_csv, write_csv


def read_raw(root, split, fit, pattern):
    """Match the files, model and decisions to the normal validation run."""
    name, _, policy = fit.method.partition(":")
    policy = policy or "standard"
    splits = run.SPLITS if split == "both" else (split,)
    rows = {}
    for part in splits:
        folder = root / "raw" / part / name / pattern
        plan = score.read_plan(folder, "raw", part, run.experiments(part))
        if (
            plan["settings"] != fit.settings
            or plan["pattern"] != pattern
            or plan["folds"] != FOLDS
        ):
            raise ValueError(f"Different protocol at {folder}")
        for row in read_csv(folder / "folds.csv"):
            if row["policy"] != policy:
                continue
            key = row["experiment"], int(row["fold"])
            if key in rows or key not in fit.folds:
                raise ValueError(f"Unexpected fold {key} in {folder}")
            if row["control"] != fit.folds[key]["control"]:
                raise ValueError(f"Different control flag at {key}")
            rows[key] = row
    if fit.folds.keys() != rows.keys():
        raise ValueError(f"Missing folds for {fit.method}")
    for name in fit.sources:

        def total(data):
            return sum(
                int(data[name, fold]["withheld"]) for fold in range(1, FOLDS + 1)
            )

        if total(fit.folds) != total(rows):
            raise ValueError(f"Different number of pairs for {name}")
    return replace(fit, folds=rows)


def summarize(key, changes, standard):
    for control in (False, True):
        group = [r for r in changes if r["control"] == control]
        gains = [r["difference_pp"] for r in group]
        differences = [
            100 * (r["current"] - standard[r["experiment"]]["current"]) for r in group
        ]
        yield dict(
            **key,
            control=control,
            scans=len(group),
            previous_pct=100 * median(r["previous"] for r in group),
            current_pct=100 * median(r["current"] for r in group),
            median_gain_pp=median(gains),
            worst_gain_pp=min(gains),
            best_gain_pp=max(gains),
            wins=sum(g > 0 for g in gains),
            median_change_from_standard_pp=median(differences),
            max_abs_change_from_standard_pp=max(map(abs, differences)),
        )


def block_scores(before, after, folds):
    """Pool energies within a scan before comparing it with any other scan."""
    grouped = defaultdict(list)
    for (name, fold), row in after.items():
        if fold in folds:
            grouped[name].append((before[name, fold], row))
    for name in sorted(grouped):
        rows = grouped[name]
        for a, b in rows:
            energy = float(b["energy"])
            if not isfinite(energy) or energy <= 0 or a["energy"] != b["energy"]:
                raise ValueError(f"Invalid block energy at {name}")
        total = sum(float(b["energy"]) for _, b in rows)
        original = 100 * (1 - sum(float(a["error"]) for a, _ in rows) / total)
        current = 100 * (1 - sum(float(b["error"]) for _, b in rows) / total)
        yield dict(
            name=name,
            control=rows[0][1]["control"] == "True",
            original=original,
            current=current,
            gain=current - original,
            fallback=sum(b["fallback"] == "True" for _, b in rows),
        )


def blocks(key, before, after):
    """Separate interpolation from extrapolation and resample complete scans."""
    sections = {str(fold): [fold] for fold in range(1, FOLDS + 1)}
    sections["interior"] = range(2, FOLDS)
    sections["all"] = range(1, FOLDS + 1)
    for section, folds in sections.items():
        scores = list(block_scores(before, after, folds))
        for control in (False, True):
            batch = [r for r in scores if r["control"] == control]
            if not batch:
                continue
            worst = min(batch, key=lambda r: r["current"])
            gains = np.array([r["gain"] for r in batch])
            samples = resample.indices([r["name"].split("/")[0] for r in batch])
            medians = np.median(gains[samples], axis=1)
            low, high = np.percentile(medians[1:], [2.5, 97.5])
            yield dict(
                **key,
                section=section,
                control=control,
                scans=len(batch),
                previous_pct=median(r["original"] for r in batch),
                current_pct=median(r["current"] for r in batch),
                median_gain_pp=medians[0],
                p025_gain_pp=low,
                p975_gain_pp=high,
                wins=int(sum(gains > 0)),
                worst_pct=worst["current"],
                worst_scan=worst["name"],
                fallback=sum(r["fallback"] for r in batch),
            )


def fold_scores(key, rows):
    """Keep enough information to recompute scan and block scores offline."""
    for r in rows.values():
        yield dict(
            method=key["after"],
            pattern=key["pattern"],
            **{k: v for k, v in r.items() if k not in ("inputs", "policy")},
        )


def tables(
    root, split, baseline, methods, patterns=raw_masks.PATTERNS, *, details=False
):
    base = report.read_method(root, baseline, split)
    raw = {p: read_raw(root, split, base, p) for p in patterns}
    scans, summary, gaps, folds = [], [], [], []
    for method in methods:
        fit = base if method == baseline else report.read_method(root, method, split)
        standard = {r["experiment"]: r for r in score.hidden_changes(base, fit)}
        for pattern, ref in raw.items():
            current = read_raw(root, split, fit, pattern)
            for fold, a in ref.folds.items():
                b = current.folds[fold]
                if (a["fallback"], a["schedule"]) != (b["fallback"], b["schedule"]):
                    raise ValueError(f"Different schedule selection at {fold}")
            changes = list(score.hidden_changes(ref, current))
            key = dict(before=base.method, after=fit.method, pattern=pattern)
            if details:
                folds.extend(fold_scores(key, current.folds))
            for record in changes:
                normal = standard[record["experiment"]]["current"]
                failed = [
                    str(i)
                    for (name, i), row in current.folds.items()
                    if name == record["experiment"] and row["fallback"] == "True"
                ]
                scans.append(
                    dict(
                        **key,
                        **record,
                        standard_current=normal,
                        fallback_folds=",".join(failed),
                    )
                )
            summary.extend(summarize(key, changes, standard))
            if pattern == "block":
                gaps.extend(blocks(key, ref.folds, current.folds))
    return summary, scans, gaps, folds


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("methods", nargs="+")
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--split", choices=(*run.SPLITS, "both"), default="development")
    cli.add_argument("--baseline", default="previous")
    cli.add_argument("--pattern", action="append", choices=raw_masks.PATTERNS)
    cli.add_argument(
        "--details", action="store_true", help="Export each fold's energies"
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    summary, scans, gaps, folds = tables(
        args.root,
        args.split,
        args.baseline,
        args.methods,
        args.pattern or raw_masks.PATTERNS,
        details=args.details,
    )
    output_directory(args.out)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "scans.csv", scans)
    if gaps:
        write_csv(args.out / "blocks.csv", gaps)
    if folds:
        write_csv(args.out / "folds.csv", folds)
    print(f"Compared {len(scans)} acquisition results in {args.out}")


if __name__ == "__main__":
    main()
