"""Score immutable fits after starting assignments, using paired references."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from ablations.measured import contrast
from ablations.run import verify
from benchmarks.holdout import FOLDS
from benchmarks.robustness import fits, run
from benchmarks.tables import check_targets, eligible_rows
from nmr_tracks import scoring
from nmr_tracks.artifacts import Scan, digest, read_csv, write_csv
from nmr_tracks.experiments import stable_path
from nmr_tracks.pairing import pair


@dataclass
class Scores:
    method: str
    settings: dict
    sources: dict
    pairs: dict
    targets: dict
    coverage: list
    folds: dict


def results(folder, cases, selection):
    """Use only the starting list for naming. Load other lists after assignment."""
    for exp in cases:
        saved = json.loads((folder / f"{exp.name}.json").read_text())
        meta = saved["meta"]
        if (
            meta["source_sha256"] != digest(exp.path / "test.ft1")
            or meta["experiment"] != exp.name
            or meta["profile"] != exp.profile
        ):
            raise ValueError(f"Different spectrum or protocol for {exp.name}")
        keep = fits.policies(saved["evidence"])[selection]
        tracks = [t for t, ok in zip(saved["tracks"], keep, strict=True) if ok]
        scan = Scan(dict(meta, tracks=len(tracks)), tracks)
        paired = pair(scan, stable_path(exp, exp.start))
        for gt, fraction, target in scoring.catalog_targets(paired):
            yield scoring.evaluate(paired, gt, fraction, target)


def read_plan(folder, task, split, cases):
    verify(folder)
    plan = json.loads((folder / "design.json").read_text())
    inputs = {e.name: digest(e.path / "test.ft1") for e in cases}
    if plan["task"] != task or plan["split"] != split or plan["inputs"] != inputs:
        raise ValueError(f"Different design or inputs at {folder}")
    return plan


def coverage(scores, split):
    """Count reported tracks once per scan, even with multiple interior lists."""
    for row, _ in scores:
        if row["target"] in ("endpoint", "control"):
            yield dict(
                split=split,
                experiment=row["experiment"],
                control=row["target"] == "control",
                tracks=row["tracks"],
                named=row["named"],
                unnamed=row["tracks"] - row["named"],
                eligible=row["eligible"],
                assigned=row["assigned"],
                ambiguous=row["ambiguous"],
                within=row["within"],
            )


def read_scores(root, name, split, selection="standard", *, signal=True):
    cases = run.experiments(split)
    folder = root / split / name
    plan = read_plan(folder / "observed", "observed", split, cases)
    scores = list(results(folder / "observed", cases, selection))
    pairs = eligible_rows([row for _, rows in scores for row in rows])
    targets = check_targets([s for s, _ in scores], pairs)
    folds = {}
    if signal:
        held = read_plan(folder / "hidden", "hidden", split, cases)
        if held["settings"] != plan["settings"]:
            raise ValueError("Full and withheld fits use different settings")
        for r in read_csv(folder / "hidden/folds.csv"):
            if r["policy"] == selection:
                key = r["experiment"], int(r["fold"])
                if key in folds or not 1 <= key[1] <= FOLDS:
                    raise ValueError(f"Invalid fold {key}")
                folds[key] = r
        for e in cases:
            for i in range(1, FOLDS + 1):
                if folds[e.name, i]["control"] != str(e.control):
                    raise ValueError(f"Different control flag at {e.name}")
        if len(folds) != len(cases) * FOLDS:
            raise ValueError(f"Unexpected folds for {name}")
    method = name if selection == "standard" else f"{name}:{selection}"
    return Scores(
        method,
        plan["settings"],
        plan["inputs"],
        pairs,
        targets,
        list(coverage(scores, split)),
        folds,
    )


def combine(a, b):
    """Combine the two original disjoint subsets for a frozen method."""
    if (
        a.method != b.method
        or a.settings != b.settings
        or a.sources.keys() & b.sources.keys()
    ):
        raise ValueError("Expected separate subsets with the same method and settings")
    return Scores(
        a.method,
        a.settings,
        a.sources | b.sources,
        a.pairs | b.pairs,
        a.targets | b.targets,
        a.coverage + b.coverage,
        a.folds | b.folds,
    )


def hidden_changes(before, after):
    """Give each acquisition equal weight after summing energy over its five folds."""
    grouped = defaultdict(list)
    if before.folds.keys() != after.folds.keys():
        raise ValueError("Different fold set")
    for key, a in before.folds.items():
        b = after.folds[key]
        if any(a[k] != b[k] for k in ("inputs", "energy", "withheld", "control")):
            raise ValueError(f"Unpaired withheld samples at {key}")
        grouped[key[0], a["control"]].append((a, b))
    for (name, control), rows in grouped.items():
        energy = sum(float(a["energy"]) for a, _ in rows)
        previous = 1 - sum(float(a["error"]) for a, _ in rows) / energy
        current = 1 - sum(float(b["error"]) for _, b in rows) / energy
        yield dict(
            experiment=name,
            control=control == "True",
            previous=previous,
            current=current,
            difference_pp=100 * (current - previous),
        )


def comparison(before, after):
    if before.sources != after.sources or before.targets != after.targets:
        raise ValueError("Different measurement or reference identities")
    key = dict(before=before.method, after=after.method)
    pooled, scans = contrast(before.pairs, after.pairs, key)
    signal = [dict(**key, **s) for s in hidden_changes(before, after)]
    return pooled, scans, signal


def summarize(before, after):
    pooled, _, signal = comparison(before, after)
    return summary(after.method, pooled, signal)


def summary(method, pooled, signal):
    totals = {r["target"]: r for r in pooled}
    row = dict(method=method)
    for target, r in totals.items():
        row[target] = r["hits_after"]
    row["recall_gain_pp"] = (
        totals["endpoint"]["difference_pp"] + totals["intermediate"]["difference_pp"]
    ) / 2
    for axis in ("h", "n"):
        r = totals["endpoint"]
        row[axis + "_mae_change_hz"] = (
            r[axis + "_mae_after_hz"] - r[axis + "_mae_before_hz"]
        )
        row[axis + "_r_change"] = (
            r[axis + "_pearson_r_after"] - r[axis + "_pearson_r_before"]
        )
    differences = [s["difference_pp"] for s in signal if not s["control"]]
    if differences:
        row.update(
            signal_gain_pp=median(differences),
            min_gain_pp=min(differences),
            won=sum(d > 0 for d in differences),
            control_gain_pp=median(s["difference_pp"] for s in signal if s["control"]),
        )
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+")
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--split", choices=(*run.SPLITS, "both"), default="development")
    cli.add_argument("--baseline", default="previous")
    cli.add_argument("--policy", choices=fits.policies([]), action="append")
    cli.add_argument("--positions-only", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()

    def load(name, selection):
        splits = run.SPLITS if args.split == "both" else (args.split,)
        scores = [
            read_scores(
                args.root, name, split, selection, signal=not args.positions_only
            )
            for split in splits
        ]
        return combine(*scores) if len(scores) == 2 else scores[0]

    base = load(args.baseline, "standard")
    rows = []
    for name in args.names:
        for policy in args.policy or ["standard"]:
            row = summarize(base, load(name, policy))
            if not rows:
                print(*row)
            print(
                *(f"{v:+.5f}" if isinstance(v, float) else v for v in row.values()),
                flush=True,
            )
            rows.append(row)
    if args.out:
        write_csv(args.out, rows)


if __name__ == "__main__":
    main()
