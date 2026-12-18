"""Audit controls and comparisons independently of local data and checkpoints."""

import json
from dataclasses import asdict

import pytest
from test_workflow import example

from ablations import design, run, summary, training
from ablations.measured import contrast, replay_start
from ablations.run import command
from benchmarks.tables import eligible_rows
from nmr_tracks import pairing, scoring
from nmr_tracks.artifacts import digest, read_csv, write_csv


def test_replaying_names_keeps_missed_labels_and_ignores_changed_starts(tmp_path):
    a, b = tmp_path / "direct", tmp_path / "fixed"
    start, target = tmp_path / "start.list", tmp_path / "target.list"
    start.write_text("A 118 8\nB 118 8.15\nC 119 9.2\n")
    target.write_text("A 118 8.10\nB 118 8.25\nC 119 9\n")
    original = example()
    original.meta.update(experiment="test/scan", method="temporal")
    paired = pairing.pair(original, start)
    paired.save(a / "paired/test/scan")
    write_csv(a / "paired/scans.csv", [paired.index_row()])
    _, rows = scoring.evaluate(paired, target)
    write_csv(a / "scores.csv", rows)
    first = eligible_rows(read_csv(a / "scores.csv"))

    fitted = example()
    fitted.meta.update(experiment="test/scan", method="temporal_fixed")
    # Swapping the paths makes reassignment perfect and frozen identity fail.
    p, q = fitted.tracks
    p["h"], q["h"] = q["h"], p["h"]
    fitted.save(b / "raw/test/scan")
    assert scoring.evaluate(pairing.pair(fitted, start), target)[0]["within"] == 2
    replayed = replay_start(a, b, first)
    (row,), _ = contrast(first, replayed, {})
    assert row["eligible"] == 3 and row["assigned_both"] == 2
    assert row["hits_before"] == row["lost"] == 2 and row["hits_after"] == 0
    p["neural_score"] = 0.9
    fitted.save(b / "raw/test/scan")
    with pytest.raises(ValueError, match="Candidate IDs"):
        replay_start(a, b, first)
    next(iter(replayed.values()))["ref_h"] = 0
    with pytest.raises(ValueError, match="reference coordinates"):
        contrast(first, replayed, {})
    with pytest.raises(ValueError, match="eligible labels"):
        contrast(first, {}, {})


def plan():
    pairs = list(design.comparisons(["points"]))
    models = {
        name: dict(
            fit=asdict(fit),
            flags=command(fit, None, 0, 1),
            checkpoints=dict(detector="detector", temporal="temporal"),
        )
        for name, fit in design.models(pairs).items()
    }
    return dict(models=models, comparisons=pairs, cases=1)


def test_validate_paired_flags_and_weights():
    spec = plan()
    summary.check_design(spec)
    fit = spec["models"]["curved-k6"]
    fit["checkpoints"]["detector"] = "other"
    with pytest.raises(ValueError, match="checkpoints"):
        summary.check_design(spec)
    fit["flags"][fit["flags"].index("0.5")] = "0.1"
    with pytest.raises(ValueError, match="options"):
        summary.check_design(spec)


def test_training_replicate_shares_only_the_unchanged_checkpoint(tmp_path, monkeypatch):
    pairs = list(design.comparisons(["features", "size"]))
    fits = design.models(pairs)
    trained = tmp_path / "training"
    training.prepare(fits, trained, replicate=1)
    jobs = {job for fit in fits.values() for job in training.jobs(fit, 1).values()}
    # Stand-ins exercise provenance and CLI routing without running training.
    for job in jobs:
        folder = trained / job.name
        filename = "detector.npz" if job.network == "detector" else "trajectory.npz"
        (folder / filename).write_text(job.name)
        (folder / "metrics.json").write_text(json.dumps(job.settings))
        hashes = [
            f"{digest(folder / name)}  {name}\n"
            for name in (filename, "metrics.json", "source.zip")
        ]
        (folder / "SHA256SUMS").write_text("".join(hashes))

    def fake_cases(dataset, cases, options, folder, workers):
        assert options["weights"].is_relative_to(trained)
        assert options["trajectory_weights"].is_relative_to(trained)
        (folder / "scores.csv").write_text("example\n")

    monkeypatch.setattr(run, "run_cases", fake_cases)
    dest = tmp_path / "evaluated"
    plan = run.run(pairs, "synthetic", dest, trained=trained, replicate=1)
    summary.check_design(plan)
    monkeypatch.setattr(
        run, "run_cases", lambda *args: pytest.fail("unnecessary refit")
    )
    assert (
        run.run(pairs, "synthetic", dest, trained=trained, replicate=1, resume=True)
        == plan
    )
    with pytest.raises(ValueError, match="Different study"):
        run.run(
            pairs,
            "synthetic",
            dest,
            trained=trained,
            replicate=1,
            resume=True,
            workers=2,
        )
    plan["models"]["matched"]["flags"] = []
    with pytest.raises(ValueError, match="Missing --weights"):
        summary.check_design(plan)
    job = training.jobs(design.MATCHED, 1)["--weights"]
    job.checkpoint(trained).write_bytes(b"edited")
    with pytest.raises(ValueError, match="Unverified"):
        job.checkpoint(trained)


def test_fold_audit_checks_per_scan_energies_and_hidden_rows(tmp_path):
    spec = plan()
    for model in spec["models"]:
        (tmp_path / model).mkdir()
        rows = [
            dict(
                experiment="A", fold=j, control=False, withheld=10, energy=100, error=j
            )
            for j in range(1, 6)
        ]
        write_csv(tmp_path / model / "scores.csv", rows)
    summary.signal(tmp_path, spec, tmp_path)
    assert float(read_csv(tmp_path / "signal.csv")[0]["median_before"]) == 0.97
    rows[0]["energy"] = 200
    write_csv(tmp_path / "curved-k6/scores.csv", rows)
    with pytest.raises(ValueError, match="hidden samples"):
        summary.signal(tmp_path, spec, tmp_path)


def test_synthetic_audit_rejects_mismatched_cases_and_impossible_hits(
    tmp_path, monkeypatch
):
    spec = plan()
    case = dict(seed=50, crowded=False, curved=True, amplitude="variable")
    monkeypatch.setattr(summary.synthetic, "conditions", lambda: [case])
    path = tmp_path / "curved/scores.csv"
    path.parent.mkdir()
    row = dict(**case, true=15, predicted=12, hits=14, height_hits=3)
    write_csv(path, [row])
    with pytest.raises(ValueError, match="counts"):
        summary.simulated(tmp_path, spec, tmp_path)
    write_csv(path, [dict(row, seed=51, hits=8)])
    with pytest.raises(ValueError, match="design"):
        summary.simulated(tmp_path, spec, tmp_path)
