"""Audit paired inputs and export small, redistributable ablation tables."""

import json
import math
from collections import defaultdict
from statistics import median

from benchmarks import holdout, synthetic
from nmr_tracks.artifacts import read_csv, write_csv

from .design import Fit
from .measured import measured
from .run import CATALOGS, CUTOFF, verify


def check_model(name, settings):
    """Audit the saved CLI arguments without needing the original weight files."""
    fit = Fit(**settings["fit"])
    actual = settings["flags"]
    expected = fit.flags()
    networks = set()
    for network, enabled, option in (
        ("detector", fit.detector == "neural", "--weights"),
        ("temporal", fit.temporal, "--trajectory-weights"),
    ):
        if not enabled:
            continue
        networks.add(network)
        if fit.retrained:
            # The trained path is specific to the replicate. Its content is
            # checked by digest when comparing the two members of each pair.
            i = len(expected)
            if len(actual) <= i + 1 or actual[i] != option or not actual[i + 1]:
                raise ValueError(f"Missing {option} for {name}")
            expected.extend(actual[i : i + 2])
    if networks != settings["checkpoints"].keys():
        raise ValueError(f"Unexpected checkpoint set for {name}")
    for catalog in CATALOGS:
        expected.extend(["--catalog", catalog])
    expected.extend(["--confidence", str(CUTOFF), "--workers"])
    if actual[:-1] != expected or int(actual[-1]) < 1:
        raise ValueError(f"Prediction options do not match {name}")


def check_design(plan):
    """Check that the only changing checkpoint belongs to the changing component."""
    models = plan["models"]
    names = {r[k] for r in plan["comparisons"] for k in ("before", "after")}
    if not names or names != models.keys():
        raise ValueError("Study model set does not match the comparisons")
    for name, settings in models.items():
        check_model(name, settings)
    for row in plan["comparisons"]:
        a, b = models[row["before"]], models[row["after"]]
        changes = {k for k in a["fit"] if a["fit"][k] != b["fit"][k]}
        factor = row["factor"]
        if changes != {factor}:
            raise ValueError(f"Unexpected changes in {row}")
        for network, factors in (
            ("detector", {"detector", "detector_width", "features"}),
            ("temporal", {"temporal", "temporal_width"}),
        ):
            changed = a["checkpoints"].get(network) != b["checkpoints"].get(network)
            if changed != (factor in factors):
                raise ValueError(f"Unexpected {network} checkpoints for {row}")


def simulated(root, plan, out):
    cases = list(synthetic.conditions())
    data, totals = [], {}
    for model in plan["models"]:
        rows = read_csv(root / model / "scores.csv")
        if len(rows) != len(cases) or len(rows) != plan["cases"]:
            raise ValueError(f"Missing simulations in {model}")
        for case, row in zip(cases, rows, strict=True):
            if any(row[k] != str(v) for k, v in case.items()):
                raise ValueError(f"Different synthetic design in {model}")
            t, p, h, joint = (
                int(row[k]) for k in ("true", "predicted", "hits", "height_hits")
            )
            if t != (50 if case["crowded"] else 15) or not 0 <= joint <= h <= min(t, p):
                raise ValueError(f"Invalid synthetic counts in {model}")
            data.append(dict(model=model, **row))
        tagged = [dict(**r, fit=model, fit_amplitude="variable") for r in rows]
        for group in synthetic.summarize(tagged):
            totals[model, group["trajectory"], group["amplitude"]] = group

    comparisons = []
    for pair in plan["comparisons"]:
        for shape in ("linear", "curved"):
            for height in synthetic.AMPLITUDES:
                a = totals[pair["before"], shape, height]
                b = totals[pair["after"], shape, height]
                row = dict(
                    **pair,
                    true_trajectory=shape,
                    true_amplitude=height,
                    scans=a["scans"],
                    true=a["true"],
                )
                for key in (
                    "predicted",
                    "hits",
                    "height_hits",
                    "precision",
                    "recall",
                    "f1",
                    "joint_recall",
                ):
                    row[key + "_before"] = a[key]
                    row[key + "_after"] = b[key]
                row["difference_f1"] = b["f1"] - a["f1"]
                row["difference_joint_pp"] = 100 * (
                    b["joint_recall"] - a["joint_recall"]
                )
                comparisons.append(row)
    write_csv(out / "synthetic.csv", comparisons)
    write_csv(out / "synthetic-scans.csv", data)


def signal(root, plan, out):
    data, targets, scores = [], {}, {}
    for model in plan["models"]:
        groups = defaultdict(list)
        for row in read_csv(root / model / "scores.csv"):
            name, fold = row["experiment"], int(row["fold"])
            energy, error = float(row["energy"]), float(row["error"])
            if not (0 < energy < math.inf and 0 <= error < math.inf):
                raise ValueError(f"Invalid energy in {model}")
            key = name, fold
            target = row["control"], int(row["withheld"]), energy
            if target[0] not in ("True", "False") or target[1] < 1:
                raise ValueError(f"Invalid fold metadata for {name}")
            if targets.setdefault(key, target) != target:
                raise ValueError(f"Different hidden samples for {name} fold {fold}")
            groups[name].append(row)
            data.append(dict(model=model, **row))
        if (
            len(groups) != plan["cases"]
            or len(targets) != plan["cases"] * holdout.FOLDS
        ):
            raise ValueError(f"Incomplete signal study in {model}")
        for name, folds in groups.items():
            if len({r["control"] for r in folds}) != 1:
                raise ValueError(f"Inconsistent control status for {name}")
            if sorted(int(r["fold"]) for r in folds) != list(
                range(1, holdout.FOLDS + 1)
            ):
                raise ValueError(f"Invalid fold coverage for {name}")
            energy = sum(float(r["energy"]) for r in folds)
            error = sum(float(r["error"]) for r in folds)
            scores[model, name] = 1 - error / energy

    comparisons = []
    for pair in plan["comparisons"]:
        for control in ("False", "True"):
            scans = [
                name for (name, f), t in targets.items() if f == 1 and t[0] == control
            ]
            if not scans:
                continue
            before = [scores[pair["before"], name] for name in scans]
            after = [scores[pair["after"], name] for name in scans]
            differences = [b - a for a, b in zip(before, after, strict=True)]
            comparisons.append(
                dict(
                    **pair,
                    control=control,
                    scans=len(scans),
                    median_before=median(before),
                    median_after=median(after),
                    median_difference_pp=100 * median(differences),
                    won=sum(d > 0 for d in differences),
                    tied=differences.count(0),
                    lost_scans=sum(d < 0 for d in differences),
                )
            )
    write_csv(out / "signal.csv", comparisons)
    write_csv(out / "signal-folds.csv", data)


def summarize(root, out):
    plan = json.loads((root / "study.json").read_text())
    check_design(plan)
    for name in plan["models"]:
        verify(root / name)
    dataset = plan["dataset"]
    out.mkdir(exist_ok=True, parents=True)
    reporter = {"measured": measured, "synthetic": simulated, "signal": signal}[dataset]
    reporter(root, plan, out)
    # Keep one record of checkpoint and source hashes regardless of model count.
    (out / f"{dataset}-design.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Saved {dataset} comparisons in {out}")
