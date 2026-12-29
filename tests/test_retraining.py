"""Audit paired evaluations without requiring the raw spectra or network weights."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from ablations import run
from benchmarks import historical, retraining, retraining_signal, retraining_windows
from benchmarks import retraining_report as report
from nmr_learning.calibration import load_calibration
from nmr_tracks.artifacts import digest, read_csv, write_csv


def test_reject_modified_weights_and_mislabeled_calibration(tmp_path):
    c = load_calibration()
    c.archive(tmp_path)
    for name in ("source.zip", "run.py", "history.csv", "detector.npz"):
        (tmp_path / name).write_bytes(b"fixture")
    settings = dict(
        network="detector", simulation="calibrated", calibration=dict(sha256=c.sha256)
    )
    (tmp_path / "metrics.json").write_text(json.dumps(settings))
    hashes = [f"{digest(p)}  {p.name}" for p in tmp_path.iterdir()]
    (tmp_path / "SHA256SUMS").write_text("\n".join(hashes) + "\n")
    weights = retraining.checkpoint(tmp_path, "detector", c)
    weights.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Unverified"):
        retraining.checkpoint(tmp_path, "detector", c)
    (tmp_path / "calibration.toml").write_text("wrong")
    with pytest.raises(ValueError, match="calibration"):
        retraining.checkpoint(tmp_path, "detector", c)


def test_historical_replay_rejects_an_unrecognized_inventory(tmp_path):
    (tmp_path / "temporal").mkdir()
    (tmp_path / "temporal/SOURCES.sha256").write_text("incorrect")
    with pytest.raises(ValueError, match="inventory"):
        with historical.original_workers(tmp_path, tmp_path):
            pytest.fail("An unverified module must never be imported")


def fake_plan(folder, model, c):
    folder.mkdir()
    new_d, new_t, fit = retraining.MODELS[model]
    checkpoints = dict(detector="new-d" if new_d else "old-d")
    flags = [*fit.flags(), "--weights", "d.npz"]
    if fit.temporal:
        checkpoints["temporal"] = "new-t" if new_t else "old-t"
        flags.extend(["--trajectory-weights", "t.npz"])
    for path in run.CATALOGS:
        flags.extend(["--catalog", path])
    flags.extend(["--confidence", str(run.CUTOFF), "--workers", "2"])
    plan = dict(
        dataset="measured",
        model=model,
        calibration=c.sha256,
        cases=40,
        inputs={"spectrum": "same"},
        code={"source": "same"},
        settings=dict(checkpoints=checkpoints, fit=asdict(fit), flags=flags),
    )
    save_plan(folder, plan)
    return plan


def save_plan(folder, plan):
    (folder / "design.json").write_text(json.dumps(plan))
    (folder / "completed.json").write_text(json.dumps(run.output_hashes(folder)))


def test_component_checkpoints_and_paired_inputs(tmp_path):
    records = {
        name: dict(
            detector=dict(checkpoint=prefix + "-d"),
            temporal=dict(checkpoint=prefix + "-t"),
        )
        for name, prefix in zip(report.PRIMARY, ("old", "new"), strict=True)
    }
    c = load_calibration()
    plans = {name: fake_plan(tmp_path / name, name, c) for name in retraining.MODELS}

    def audit():
        return report.paired_plan(tmp_path, "measured", records, c, {"source": "same"})

    assert len(audit()["comparisons"]) == len(report.COMPARISONS)
    folder = tmp_path / "new-detector"
    changed = plans["new-detector"]
    changed["settings"]["flags"][-3] = "0.3"
    save_plan(folder, changed)
    with pytest.raises(ValueError, match="Prediction options"):
        audit()
    changed["settings"]["flags"][-3] = str(run.CUTOFF)
    changed["inputs"]["spectrum"] = "different"
    save_plan(folder, changed)
    with pytest.raises(ValueError, match="Unpaired"):
        audit()
    changed["settings"]["checkpoints"]["temporal"] = "new-t"
    save_plan(folder, changed)
    with pytest.raises(ValueError, match="checkpoint"):
        audit()
    (folder / "design.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete"):
        audit()


def test_full_spectrum_comparison_requires_identical_inputs(tmp_path):
    c = load_calibration()
    rows = []
    for exp, p, seed, missing in retraining.full_cases(c):
        rows.append(
            dict(
                experiment=exp.name,
                seed=seed,
                missing=missing,
                control=exp.control,
                true=p.group.count,
                predicted=p.group.count,
                hits=p.group.count,
                height_hits=0,
                inputs=f"example-{seed}-{missing}",
            )
        )
    assert len(rows) == 160
    assert len({r["seed"] for r in rows}) == 80
    for model in report.PRIMARY:
        folder = tmp_path / model
        folder.mkdir()
        write_csv(folder / "scores.csv", rows)
    plan = dict(models=report.PRIMARY, cases=160)
    report.full_tables(tmp_path, plan, c, tmp_path)
    saved = [r for r in read_csv(tmp_path / "full.csv") if r["group"] == "all"]
    assert len(saved) == 4
    for row in saved:
        assert row["scans"] == "80"
        assert float(row["f1"]) == 1
        assert float(row["joint_recall"]) == 0
    rows[-1]["inputs"] = "different"
    write_csv(tmp_path / "calibrated/scores.csv", rows)
    with pytest.raises(ValueError, match="Different synthetic"):
        report.full_tables(tmp_path, plan, c, tmp_path)


def test_network_comparison_rejects_different_tensors(tmp_path):
    records = {}
    for model in report.PRIMARY:
        folder = tmp_path / model
        folder.mkdir()
        rows = [
            dict(
                simulation=simulation,
                inputs=simulation,
                true=20,
                spectra=1024,
                tracks=4096,
                threshold=0.52,
            )
            for simulation in ("archived", "legacy", "calibrated")
        ]
        write_csv(folder / "scores.csv", rows)
        records[model] = dict(
            detector=dict(metrics=dict(validation=dict(threshold=0.52)))
        )
    plan = dict(models=report.PRIMARY)
    report.network_tables(tmp_path, plan, records, tmp_path)
    assert len(read_csv(tmp_path / "networks.csv")) == 6
    rows[0]["inputs"] = "different"
    write_csv(tmp_path / "calibrated/scores.csv", rows)
    with pytest.raises(ValueError, match="Unpaired"):
        report.network_tables(tmp_path, plan, records, tmp_path)


def test_scans_and_scores_are_weighted_correctly():
    totals = report.pooled(
        [
            dict(true=3, predicted=1, hits=1, height_hits=1),
            dict(true=1, predicted=2, hits=1, height_hits=0),
        ]
    )
    assert totals["recall"] == 2 / 4
    assert totals["precision"] == 2 / 3
    assert totals["f1"] == 4 / 7
    assert totals["joint_recall"] == 1 / 4


def test_study_scope_matches_weight_usage():
    assert set(retraining.models_for("measured")) == set(retraining.MODELS)
    assert retraining.models_for("networks") == report.PRIMARY
    combinations = {(False, False), (False, True), (True, False), (True, True)}
    for dataset in ("signal", "synthetic", "full"):
        assert {
            retraining.MODELS[model][:2] for model in retraining.models_for(dataset)
        } == combinations


def test_supplementary_signal_fits_cover_other_measured_models(tmp_path, monkeypatch):
    seen = []

    def record(args, model, dataset, folder, calibration):
        assert dataset == "signal"
        assert folder.name == model
        assert folder.is_dir()
        seen.append(model)

    monkeypatch.setattr(retraining, "run_model", record)
    args = SimpleNamespace(root=tmp_path)
    retraining_signal.additional_fits(args, load_calibration())
    primary = retraining.models_for("signal")
    assert (*primary, *seen) == report.report_models("signal")
    assert {p.name for p in (tmp_path / "signal").iterdir()} == set(seen)
    with pytest.raises(ValueError, match="already exist"):
        retraining_signal.additional_fits(args, load_calibration())


def test_fitted_proposal_errors_use_physical_units_and_whole_tracks():
    target = np.zeros((3, 3, 8))
    target[:, 2] = np.log(3)
    estimated = target.copy()
    estimated[:, 0] = 0.5
    estimated[:, 1, :2] = 1
    estimated[1, 2] += np.log(1.11)
    estimated[2, 1, -1] = -2
    stats = retraining_windows.errors(target, estimated, (-0.01, 0.08))
    assert stats["h_rms_ppm"] == pytest.approx(0.005)
    assert stats["n_first_ppm"] == pytest.approx(0.08)
    assert stats["n_last_ppm"] == 0
    assert stats["n_rms_ppm"] == pytest.approx(0.04)
    assert stats["complete"] == 2
    assert stats["joint"] == 1
