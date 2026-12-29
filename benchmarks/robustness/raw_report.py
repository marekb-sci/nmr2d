"""Report the paired sensitivity to preprocessing and to contiguous gaps."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median

from benchmarks.holdout import FOLDS
from benchmarks.robustness import raw_masks, report, run, score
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


def tables(root, split, baseline, methods, patterns=raw_masks.PATTERNS):
    base = report.read_method(root, baseline, split)
    raw = {p: read_raw(root, split, base, p) for p in patterns}
    scans, summary = [], []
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
    return summary, scans


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("methods", nargs="+")
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--split", choices=(*run.SPLITS, "both"), default="development")
    cli.add_argument("--baseline", default="previous")
    cli.add_argument("--pattern", action="append", choices=raw_masks.PATTERNS)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    summary, scans = tables(
        args.root,
        args.split,
        args.baseline,
        args.methods,
        args.pattern or raw_masks.PATTERNS,
    )
    output_directory(args.out)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "scans.csv", scans)
    print(f"Compared {len(scans)} acquisition results in {args.out}")


if __name__ == "__main__":
    main()
