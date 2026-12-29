"""Audit paired checkpoint replays and publish compact comparison tables."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ablations import measured, run, summary
from benchmarks import historical, retraining, retraining_windows
from benchmarks.fidelity import CHECKS
from nmr_learning.calibration import load_calibration
from nmr_tracks.artifacts import digest, read_csv, write_csv

PRIMARY = retraining.PRIMARY
COMPARISONS = (
    PRIMARY,
    ("previous", "new-detector"),
    ("previous", "new-temporal"),
    ("new-detector", "calibrated"),
    ("new-temporal", "calibrated"),
    ("previous-linear", "calibrated-linear"),
    ("previous-direct", "calibrated-direct"),
)


def training(args, calibration, out):
    """Check training budgets, snapshot and checkpoint selection before scoring."""
    records = {name: {} for name in PRIMARY}
    for network in ("detector", "temporal"):
        detector = network == "detector"
        history = []
        for model in PRIMARY:
            new = model == "calibrated"
            folder = args.trained / network if new else args.previous
            if not new and not detector:
                folder = folder / "temporal"
            weights = retraining.checkpoint(
                folder, network, calibration if new else None
            )
            report = json.loads((folder / "metrics.json").read_text())
            if new:
                expected = json.loads(json.dumps(calibration.metadata(network)))
                expected.update(
                    width=64,
                    trajectory="linear" if detector else "curved",
                    amplitude="variable",
                )
                if detector:
                    expected["features"] = "full"
                if any(report.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Unexpected training settings in {folder}")
            steps = read_csv(folder / "history.csv")
            if [int(s["step"]) for s in steps] != list(range(500, 8001, 500)):
                raise ValueError(f"Incomplete training history for {folder}")
            key, choose = ("f1", max) if detector else ("loss", min)
            best = choose(steps, key=lambda s: float(s[key]))
            validation = report["validation"]
            if (
                int(best["step"]) != validation["step"]
                or float(best[key]) != validation[key]
            ):
                raise ValueError(f"Unexpected validation selection for {folder}")
            history.extend(dict(model=model, **row) for row in steps)
            records[model][network] = dict(
                checkpoint=digest(weights),
                report_sha256=digest(folder / "metrics.json"),
                history_sha256=digest(folder / "history.csv"),
                source_sha256=digest(folder / "source.zip") if new else None,
                metrics=report,
            )
        a, b = [records[m][network] for m in PRIMARY]
        fields = (
            "steps",
            "batch_size",
            "parameters",
            "train_seed",
            "validation_seed",
            "test_seed",
        )
        if a["checkpoint"] == b["checkpoint"] or any(
            a["metrics"][k] != b["metrics"][k] for k in fields
        ):
            raise ValueError(f"Unmatched training runs for {network}")
        write_csv(out / f"{network}-history.csv", history)
    return records


def verify_model(folder, dataset, model, records):
    run.verify(folder)
    plan = json.loads((folder / "design.json").read_text())
    new_detector, new_temporal, fit = retraining.MODELS[model]
    detector = records["calibrated" if new_detector else "previous"]
    expected = {"detector": detector["detector"]["checkpoint"]}
    if fit.temporal:
        temporal = records["calibrated" if new_temporal else "previous"]
        expected["temporal"] = temporal["temporal"]["checkpoint"]
    settings = plan.pop("settings")
    if (
        plan.pop("model") != model
        or plan["dataset"] != dataset
        or settings["fit"] != asdict(fit)
        or settings["checkpoints"] != expected
    ):
        raise ValueError(f"Unexpected model or checkpoint in {folder}")
    # Every replay passes explicit weight paths, even for the previous pair.
    # The ablation checker uses "retrained" to require these CLI arguments.
    explicit = dict(settings["fit"], retrained=True)
    summary.check_model(model, dict(settings, fit=explicit))
    return plan, settings


def report_models(dataset):
    """Include the secondary refits from benchmarks.retraining_signal."""
    return retraining.models_for("measured" if dataset == "signal" else dataset)


def paired_plan(root, dataset, records, calibration, code):
    """Require identical input files, code, calibration and cases for each pair."""
    models = report_models(dataset)
    settings = {}
    reference = None
    for model in models:
        plan, settings[model] = verify_model(root / model, dataset, model, records)
        if reference is not None and plan != reference:
            raise ValueError(f"Unpaired evaluation in {root / model}")
        if plan["calibration"] != calibration.sha256 or plan["code"] != code:
            raise ValueError(f"Different calibration or source code in {root / model}")
        reference = plan
    return dict(
        **reference,
        models=settings,
        comparisons=[
            dict(before=a, after=b)
            for a, b in COMPARISONS
            if a in models and b in models
        ],
    )


def split(name):
    return "check" if name in CHECKS else "development"


def measured_tables(root, plan, out):
    """Score paired changes on identical labels, retaining the original internal split."""
    pairs, groups = {}, []
    reference = None
    for model, settings in plan["models"].items():
        folder = root / model
        pairs[model], inputs = measured.read_model(folder, settings, plan)
        if reference is not None and inputs != reference:
            raise ValueError(f"Different acquisition or target lists in {folder}")
        reference = inputs
        for row in read_csv(folder / "evaluation/groups.csv"):
            groups.append(dict(model=model, **row))
    results, scans = [], []
    for key in plan["comparisons"]:
        a, b = pairs[key["before"]], pairs[key["after"]]
        pooled, details = measured.contrast(a, b, key)
        results.extend(dict(subset="all", **row) for row in pooled)
        scans.extend(dict(split=split(row["experiment"]), **row) for row in details)
        for subset in ("development", "check"):
            first = {k: v for k, v in a.items() if split(k[1]) == subset}
            last = {k: b[k] for k in first}
            pooled, _ = measured.contrast(first, last, key)
            results.extend(dict(subset=subset, **row) for row in pooled)
    write_csv(out / "groups.csv", groups)
    write_csv(out / "measured.csv", results)
    write_csv(out / "measured-scans.csv", scans)


def signal_tables(root, plan, out):
    summary.signal(root, plan, out)
    scans = defaultdict(list)
    for row in read_csv(out / "signal-folds.csv"):
        scans[row["experiment"]].append(row)
    results = []
    for name, folds in scans.items():
        scores = {}
        for model in plan["models"]:
            rows = [r for r in folds if r["model"] == model]
            energy = sum(float(r["energy"]) for r in rows)
            scores[model] = 1 - sum(float(r["error"]) for r in rows) / energy
        results.append(
            dict(
                experiment=name,
                split=split(name),
                control=folds[0]["control"],
                **scores,
                difference_pp=100 * (scores["calibrated"] - scores["previous"]),
            )
        )
    write_csv(out / "signal-scans.csv", results)


def pooled(rows):
    counts = {
        k: sum(int(r[k]) for r in rows)
        for k in ("true", "predicted", "hits", "height_hits")
    }
    t, p, h = (counts[k] for k in ("true", "predicted", "hits"))
    return dict(
        scans=len(rows),
        **counts,
        precision=h / max(1, p),
        recall=h / t,
        f1=2 * h / (t + p),
        joint_recall=counts["height_hits"] / t,
    )


def full_tables(root, plan, calibration, out):
    cases = list(retraining.full_cases(calibration))
    data, groups, fingerprints = [], defaultdict(list), {}
    for model in plan["models"]:
        rows = read_csv(root / model / "scores.csv")
        if len(rows) != len(cases) or len(rows) != plan["cases"]:
            raise ValueError(f"Missing full spectra for {model}")
        for (exp, p, seed, missing), row in zip(cases, rows, strict=True):
            keys = (exp.name, seed, missing, exp.control, p.group.count)
            values = tuple(
                row[k] for k in ("experiment", "seed", "missing", "control", "true")
            )
            if (
                values != tuple(map(str, keys))
                or fingerprints.setdefault(keys, row["inputs"]) != row["inputs"]
            ):
                raise ValueError(
                    f"Different synthetic acquisition for {model} at {keys}"
                )
            hits, pred, joint = (
                int(row[k]) for k in ("hits", "predicted", "height_hits")
            )
            if not 0 <= joint <= hits <= min(pred, p.group.count):
                raise ValueError(f"Invalid track counts in {model} at {keys}")
            data.append(dict(model=model, **row))
            for group in ("all", "control" if exp.control else "changing", p.protein):
                groups[model, group, missing].append(row)
    write_csv(out / "full-scans.csv", data)
    write_csv(
        out / "full.csv",
        [
            dict(model=m, group=group, missing=gaps, **pooled(rows))
            for (m, group, gaps), rows in groups.items()
        ],
    )


def network_tables(root, plan, records, out):
    data, counts = [], {}
    for model in plan["models"]:
        rows = read_csv(root / model / "scores.csv")
        if [r["simulation"] for r in rows] != ["archived", "legacy", "calibrated"]:
            raise ValueError(f"Missing test distribution for {model}")
        for row in rows:
            simulation = row["simulation"]
            sample = row["true"], row["inputs"]
            if (
                int(row["spectra"]) != 1024
                or int(row["tracks"]) != 4096
                or counts.setdefault(simulation, sample) != sample
                or abs(
                    float(row["threshold"])
                    - records[model]["detector"]["metrics"]["validation"]["threshold"]
                )
                > 1e-6
            ):
                raise ValueError(f"Unpaired network evaluation in {model}")
            data.append(dict(model=model, **row))
    write_csv(out / "networks.csv", data)


def filter_table(folder, out):
    """Verify that the sensitivity check reused every fold and unchanged fit."""
    expected = {
        (r["model"], r["experiment"], r["fold"]): r
        for r in read_csv(out / "signal-folds.csv")
        if r["model"] in ("previous", "new-detector")
    }
    data = read_csv(folder / "detector-filter.csv")
    for row in data:
        key = row["model"], row["experiment"], row["fold"]
        ref = expected.pop(key, None)
        if not ref or (ref["tracks"], ref["energy"], ref["error"]) != (
            row["retained"],
            row["energy"],
            row["error"],
        ):
            raise ValueError(f"Different or repeated fit for {key}")
    if expected:
        raise ValueError("Missing signal folds in confidence filter check")
    write_csv(out / "detector-filter.csv", data)


def report(args, out):
    import platform

    import numpy
    import scipy
    import torch

    calibration = load_calibration(args.calibration)
    records = training(args, calibration, out)
    code = {str(p): digest(p) for p in retraining.sources()}
    datasets = {}
    for dataset in retraining.DATASETS:
        root = args.root / dataset
        plan = paired_plan(root, dataset, records, calibration, code)
        if dataset == "measured":
            measured_tables(root, plan, out)
        elif dataset == "signal":
            signal_tables(root, plan, out)
        elif dataset == "synthetic":
            summary.simulated(root, plan, out)
        elif dataset == "full":
            full_tables(root, plan, calibration, out)
        else:
            network_tables(root, plan, records, out)
        datasets[dataset] = dict(
            cases=plan["cases"],
            inputs=plan["inputs"],
            checkpoints={name: s["checkpoints"] for name, s in plan["models"].items()},
        )
    if args.windows is not None:
        retraining_windows.evaluate(
            args.windows, records, calibration, args.previous, args.trained, out
        )
    if args.filter_check:
        filter_table(args.filter_check, out)
    manifest = dict(
        calibration=calibration.sha256,
        historical=dict(
            revision=historical.REVISION, inventory_sha256=historical.INVENTORY
        ),
        evaluation=dict(
            python=platform.python_version(),
            numpy=numpy.__version__,
            scipy=scipy.__version__,
            torch=str(torch.__version__),
            device="cpu",
        ),
        training=records,
        prediction=dict(
            confidence=run.CUTOFF,
            flags={
                name: fit.flags() for name, (_, _, fit) in retraining.MODELS.items()
            },
        ),
        datasets=datasets,
        code=code,
        analysis={
            str(p): digest(p)
            for p in (
                Path("benchmarks/retraining_report.py"),
                Path("benchmarks/retraining_windows.py"),
                Path("benchmarks/retraining_signal.py"),
                Path("benchmarks/retraining_figure.py"),
                Path("benchmarks/windows.py"),
                Path("benchmarks/tables.py"),
                Path("ablations/measured.py"),
                Path("ablations/summary.py"),
                Path("benchmarks/fidelity.py"),
            )
        },
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument(
        "--windows", type=Path, help="fitted temporal window caches for both detectors"
    )
    cli.add_argument(
        "--filter-check",
        type=Path,
        help="directory with confidence filter diagnostics",
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--trained", type=Path, default=Path("runs/training/hsqc-v1"))
    cli.add_argument("--previous", type=Path, default=Path("learning"))
    cli.add_argument("--calibration", type=Path)
    args = cli.parse_args(argv)
    if args.out.exists():
        cli.error(f"Choose a fresh output directory instead of {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "results"
        out.mkdir()
        report(args, out)
        out.rename(args.out)


if __name__ == "__main__":
    main()
