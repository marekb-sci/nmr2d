"""Verify the settings and artifacts of completed synthetic training runs."""

import argparse
import hashlib
import json
import shlex
from pathlib import Path
from zipfile import ZipFile

from benchmarks.retraining import checkpoint
from nmr_learning.calibration import load_calibration
from nmr_learning.colab import SNAPSHOT
from nmr_tracks.artifacts import digest, read_csv, write_csv


def arguments(folder, report, calibration, snapshots):
    """Reconstruct a Colab command using a reproducible snapshot when possible."""
    device = report["device"].split()[-1]
    if device not in ("T4", "A100", "L4", "cpu"):
        raise ValueError(f"Unknown Colab device {report['device']}")
    flags = ["--network", report["network"], "--gpu", device]
    for key in (
        "simulation",
        "amplitude",
        "steps",
        "width",
        "trajectory",
        "batch_size",
    ):
        flags.extend(["--" + key.replace("_", "-"), str(report[key])])
    flags.extend(["--seed", str(report["train_seed"])])
    if calibration:
        path = snapshots.get(calibration.sha256, folder / "calibration.toml")
        flags.extend(["--calibration", str(path)])
    if report["network"] == "detector":
        flags.extend(["--features", report["features"]])
    if report.get("augmentation"):
        flags.extend(
            ["--legacy-fraction", str(report["augmentation"]["legacy_fraction"])]
        )
    return shlex.join([*flags, "--out", str(folder)])


def record(folder, snapshots=None):
    report = json.loads((folder / "metrics.json").read_text())
    network = report["network"]
    if network != folder.name or network not in ("detector", "temporal"):
        raise ValueError(f"Different network at {folder}")
    if report["simulation"] not in ("legacy", "calibrated"):
        raise ValueError(f"Unknown training simulation in {folder}")
    mixed = report.get("augmentation", {})
    calibrated = report["simulation"] == "calibrated"
    calibration = load_calibration(folder / "calibration.toml") if calibrated else None
    weights = checkpoint(folder, network, calibration)
    if not calibrated:
        manifest = (folder / "SHA256SUMS").read_text().splitlines()
        for file in ("source.zip", "run.py"):
            if f"{digest(folder / file)}  {file}" not in manifest:
                raise ValueError(f"Unverified {file} in {folder}")
    history = read_csv(folder / "history.csv")
    selected = report["validation"]["step"]
    if int(history[-1]["step"]) != report["steps"] or not any(
        int(row["step"]) == selected for row in history
    ):
        raise ValueError(f"Inconsistent training history in {folder}")
    with ZipFile(folder / "source.zip") as source:
        if not calibrated and (
            SNAPSHOT in source.namelist() or "calibration" in report
        ):
            raise ValueError(f"Unexpected calibration for legacy training in {folder}")
        if calibrated:
            if source.read(SNAPSHOT) != calibration.source:
                raise ValueError(f"Inconsistent calibration in {folder}")
            metadata = json.loads(json.dumps(calibration.metadata(network)))
            if any(report.get(k) != v for k, v in metadata.items()):
                raise ValueError(f"Different simulator in {folder}")
        if mixed:
            module = source.read("nmr_learning/mixtures.py")
            if hashlib.sha256(module).hexdigest() != mixed["implementation"]:
                raise ValueError(f"Different mixture code in {folder}")
            count = round(report["batch_size"] * mixed["legacy_fraction"])
            if (
                not calibrated
                or mixed["selection"] != "calibrated"
                or mixed["legacy_count"] != count
                or mixed["calibrated_count"] != report["batch_size"] - count
            ):
                raise ValueError(f"Inconsistent mixture in {folder}")
        code = hashlib.sha256()
        for name in sorted(source.namelist()):
            if name.endswith(".py"):
                code.update(name.encode())
                code.update(hashlib.sha256(source.read(name)).digest())

    metric = "f1" if network == "detector" else "loss"
    return dict(
        experiment=folder.parent.name,
        network=network,
        simulation=report["simulation"],
        calibration=calibration.id if calibrated else "",
        gap_probability=calibration.training.gap_probability if calibrated else "",
        legacy_per_batch=mixed.get(
            "legacy_count", 0 if calibrated else report["batch_size"]
        ),
        trajectory=report["trajectory"],
        amplitude=report["amplitude"],
        width=report["width"],
        seed=report["train_seed"],
        batch_size=report["batch_size"],
        steps=report["steps"],
        selected_step=selected,
        device=report["device"],
        seconds=round(report["seconds"], 2),
        metric=metric,
        validation=report["validation"][metric],
        test=report["test"][metric],
        threshold=report["validation"].get("threshold", ""),
        code_sha256=code.hexdigest(),
        calibration_sha256=calibration.sha256 if calibrated else "",
        checkpoint_sha256=digest(weights),
        archive_sha256=digest(folder / "source.zip"),
        launcher_sha256=digest(folder / "run.py"),
        arguments=arguments(folder, report, calibration, snapshots or {}),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/improvement/training"))
    cli.add_argument("--reference", type=Path, default=Path("runs/training/hsqc-v1"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    folders = [args.reference / name for name in ("detector", "temporal")]
    folders.extend(path.parent for path in sorted(args.root.glob("*/*/metrics.json")))
    paths = sorted((args.root.parent / "calibrations").glob("*.toml"))
    paths.append(Path("nmr_learning/calibrations/v1.toml"))
    snapshots = {digest(p): p for p in paths}
    rows = [record(f, snapshots) for f in folders]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    print(f"Verified {len(rows)} training jobs in {args.out}")


if __name__ == "__main__":
    main()
