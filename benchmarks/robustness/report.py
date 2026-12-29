"""Summarize paired fits and scan-level sensitivity for a fixed list of methods."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from ablations.run import verify
from benchmarks.retraining_report import pooled
from benchmarks.robustness import fits, run, score, simulate
from nmr_tracks.artifacts import output_directory, read_csv, write_csv


def read_method(root, method, split):
    name, _, policy = method.partition(":")
    policy = policy or "standard"
    if policy not in fits.policies([]) or Path(name).name != name or name in ("", ".."):
        raise ValueError(f"Unknown method or policy {method}")
    splits = run.SPLITS if split == "both" else (split,)
    data = [score.read_scores(root, name, part, policy) for part in splits]
    return score.combine(*data) if len(data) == 2 else data[0]


def sensitivity(scans, signal):
    """Leave a whole acquisition out, including every one of its temperature lists."""
    movers = {r["experiment"]: r["difference_pp"] for r in signal if not r["control"]}
    counts = defaultdict(dict)
    for r in scans:
        counts[r["target"]][r["experiment"]] = (
            r["hits_after"] - r["hits_before"],
            r["eligible"],
        )

    def gain(target, omit):
        kept = [pair for name, pair in counts[target].items() if name != omit]
        hits, total = np.sum(kept, axis=0)
        return 100 * hits / total

    leave_one = []
    for omit in movers:
        recall = (gain("endpoint", omit) + gain("intermediate", omit)) / 2
        q = median(v for name, v in movers.items() if name != omit)
        leave_one.append((recall, q))
    low, high = np.min(leave_one, axis=0), np.max(leave_one, axis=0)
    return dict(
        recall_min_without_one_pp=low[0],
        recall_max_without_one_pp=high[0],
        q_min_without_one_pp=low[1],
        q_max_without_one_pp=high[1],
        max_gain_pp=max(movers.values()),
    )


def simulation_rows(root, study, fit):
    name, _, policy = fit.method.partition(":")
    folder = root / "simulation" / name / study
    verify(folder)
    plan = json.loads((folder / "design.json").read_text())
    if plan["study"] != study or plan["settings"] != fit.settings:
        raise ValueError(f"Different measured and synthetic settings for {fit.method}")
    rows = [
        r
        for r in read_csv(folder / "scores.csv")
        if r["policy"] == (policy or "standard")
    ]
    if len(rows) != plan["cases"] or len(rows) != len(list(simulate.cases(study))):
        raise ValueError(f"Missing simulations in {folder}")
    return rows


def path_comparison(before, after):
    """Pool path counts, checking that the signal and truth match for every case."""
    subsets = defaultdict(list)
    for left, right in zip(before, after, strict=True):
        if any(left[k] != right[k] for k in ("seed", "inputs", "condition", "true")):
            raise ValueError("Unpaired simulated acquisitions")
        subsets[left["condition"]].append((left, right))
    for condition, pairs in subsets.items():
        a = pooled([p[0] for p in pairs])
        b = pooled([p[1] for p in pairs])
        changes = [
            pooled([right])["f1"] - pooled([left])["f1"] for left, right in pairs
        ]
        yield dict(
            condition=condition,
            **b,
            unmatched=b["predicted"] - b["hits"],
            f1_gain_pp=100 * (b["f1"] - a["f1"]),
            precision_gain_pp=100 * (b["precision"] - a["precision"]),
            recall_gain_pp=100 * (b["recall"] - a["recall"]),
            improved=sum(d > 0 for d in changes),
            tied=sum(d == 0 for d in changes),
            worse=sum(d < 0 for d in changes),
        )


def tables(root, split, baseline, methods, studies, details=False):
    base = read_method(root, baseline, split)
    reference = {s: simulation_rows(root, s, base) for s in studies}
    results = defaultdict(list)
    for method in methods:
        fit = base if method == baseline else read_method(root, method, split)
        totals, scans, signal = score.comparison(base, fit)
        row = score.summary(fit.method, totals, signal)
        row.update(sensitivity(scans, signal))
        results["summary"].append(row)
        results["positions"].extend(totals)
        if details:
            results["scans"].extend(scans)
            results["signal"].extend(signal)
        for study, ref in reference.items():
            current = simulation_rows(root, study, fit)
            for record in path_comparison(ref, current):
                results["synthetic"].append(
                    dict(before=base.method, after=fit.method, study=study, **record)
                )
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "methods", nargs="+", help="run name, optionally followed by :policy"
    )
    cli.add_argument("--baseline", default="previous")
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--split", choices=(*run.SPLITS, "both"), default="development")
    cli.add_argument(
        "--study", action="append", choices=(*simulate.PROTOCOLS, "stress", "voigt")
    )
    cli.add_argument("--details", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    records = tables(
        args.root,
        args.split,
        args.baseline,
        args.methods,
        args.study or [],
        args.details,
    )
    output_directory(args.out)
    for name, rows in records.items():
        write_csv(args.out / f"{name}.csv", rows)
        print(f"{len(rows)} rows in {name}")


if __name__ == "__main__":
    main()
