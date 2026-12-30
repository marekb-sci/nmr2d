"""Summarize paired fits and scan-level sensitivity for a fixed list of methods."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from ablations.run import verify
from benchmarks.robustness import fits, run, score, simulate
from benchmarks.synthetic import pooled
from nmr_tracks import scoring
from nmr_tracks.artifacts import output_directory, read_csv, write_csv
from nmr_tracks.references import within_tolerance


def read_method(root, method, split, *, signal=True):
    name, _, policy = method.partition(":")
    policy = policy or "standard"
    if policy not in fits.policies([]) or Path(name).name != name or name in ("", ".."):
        raise ValueError(f"Unknown method or policy {method}")
    splits = run.SPLITS if split == "both" else (split,)
    data = [
        score.read_scores(root, name, part, policy, signal=signal) for part in splits
    ]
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
        if left.get("matching") != right.get("matching") or left.get(
            "listed"
        ) != right.get("listed"):
            raise ValueError("Different matching rules or starting lists")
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


def accuracy(pairs, axis):
    """Keep offsets in the primary errors. Also check within-list variation."""
    groups = defaultdict(list)
    for r in pairs:
        groups[r["experiment"], r["target_c"]].append(
            (r[f"gt_{axis}_hz"], r[f"predicted_{axis}_hz"])
        )
    if not groups:
        return dict(mae_hz=None, median_hz=None, p95_hz=None, r=None, centered_r=None)
    lists = [np.asarray(rows) for rows in groups.values()]
    ref, fit = np.concatenate(lists).T
    mae, r = scoring.statistics(ref, fit)
    median, p95 = np.percentile(abs(fit - ref), [50, 95])
    centered = np.concatenate([a - a.mean(axis=0) for a in lists])
    _, centered_r = scoring.statistics(*centered.T)
    return dict(mae_hz=mae, median_hz=median, p95_hz=p95, r=r, centered_r=centered_r)


def hit_changes(before, after):
    """List the labels behind each gain and loss, including missing assignments."""
    split = {r["experiment"]: r["split"] for r in after.coverage}
    for key, a in before.pairs.items():
        b = after.pairs[key]
        if (a["status"] == "within") == (b["status"] == "within"):
            continue
        target, experiment, temperature, label = key
        row = dict(
            before=before.method,
            after=after.method,
            split=split[experiment],
            experiment=experiment,
            target=target,
            target_c=temperature,
            assignment=label,
            change="gained" if b["status"] == "within" else "lost",
        )
        for side, record in (("before", a), ("after", b)):
            row[f"status_{side}"] = record["status"]
            row[f"track_{side}"] = record["track"]
            for field in ("ambiguous", "err_h", "err_n"):
                row[f"{field}_{side}"] = record[field] if record["track"] else None
        yield row


def diagnostics(before, after, results):
    """Repeat scoring at several tolerances without reassigning or refitting."""
    groups = defaultdict(list)
    for key, a in before.pairs.items():
        target, experiment, _, _ = key
        for protein in ("all", experiment.split("/")[0]):
            groups[target, protein].append((a, after.pairs[key]))
    for (target, protein), rows in groups.items():
        info = dict(
            before=before.method,
            after=after.method,
            target=target,
            protein=protein,
            eligible=len(rows),
        )
        for multiple in (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2):
            rates = dict(**info, scale=multiple)
            for name, records in zip(("before", "after"), zip(*rows), strict=True):
                rates[f"hits_{name}"] = sum(
                    within_tolerance((r["err_h"] / multiple, r["err_n"] / multiple))
                    for r in records
                    if r["track"]
                )
            results["tolerances"].append(rates)
        if target == "control":
            continue
        common = [(a, b) for a, b in rows if a["track"] and b["track"]]
        for axis in ("h", "n"):
            record = dict(**info, axis=axis, assigned_both=len(common))
            for i, side in enumerate(("before", "after")):
                metrics = accuracy([row[i] for row in common], axis)
                record.update({f"{key}_{side}": v for key, v in metrics.items()})
            results["shifts"].append(record)


def tables(
    root, split, baseline, methods, studies, details=False, *, positions_only=False
):
    def read(method):
        return read_method(root, method, split, signal=not positions_only)

    base = read(baseline)
    reference = {s: simulation_rows(root, s, base) for s in studies}
    results = defaultdict(list)
    for method in methods:
        fit = base if method == baseline else read(method)
        totals, scans, signal = score.comparison(base, fit)
        row = score.summary(fit.method, totals, signal)
        if not positions_only:
            row.update(sensitivity(scans, signal))
        results["summary"].append(row)
        results["positions"].extend(totals)
        if details:
            results["scans"].extend(scans)
            if not positions_only:
                results["signal"].extend(signal)
            for change in hit_changes(base, fit):
                results["changes"].append(change)
            results["coverage"].extend(
                dict(method=fit.method, **s) for s in fit.coverage
            )
            diagnostics(base, fit, results)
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
    cli.add_argument(
        "--positions-only",
        action="store_true",
        help="Skip measured hidden folds for fits run with --task observed only",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    records = tables(
        args.root,
        args.split,
        args.baseline,
        args.methods,
        args.study or [],
        args.details,
        positions_only=args.positions_only,
    )
    output_directory(args.out)
    for name, rows in records.items():
        write_csv(args.out / f"{name}.csv", rows)
        print(f"{len(rows)} rows in {name}")


if __name__ == "__main__":
    main()
