"""Recompute the reported comparisons using only published, non-identifying tables."""

import json
from pathlib import Path

import pytest

from ablations import summary
from benchmarks import retraining_report as report
from benchmarks import retraining_windows
from nmr_learning.calibration import load_calibration
from nmr_tracks.artifacts import read_csv, write_csv

RESULTS = Path("docs/results/retraining")


def rows(filename, model):
    return [
        {k: v for k, v in row.items() if k != "model"}
        for row in read_csv(RESULTS / filename)
        if row["model"] == model
    ]


def test_replayed_baselines_reproduce_the_previous_publication():
    published = RESULTS.parent
    for model, shape in (("previous", "curved"), ("previous-linear", "linear")):
        old = [
            {k: v for k, v in r.items() if k not in ("amplitude", "trajectory")}
            for r in read_csv(published / "groups.csv")
            if r["trajectory"] == shape and r["amplitude"] == "variable"
        ]
        assert rows("groups.csv", model) == old
    earlier = {
        (r["experiment"], r["fold"]): r
        for r in read_csv(published / "signal-folds.csv")
        if r["trajectory"] == "curved" and r["amplitude"] == "variable"
    }
    for r in rows("signal-folds.csv", "previous"):
        old = earlier.pop((r["experiment"], r["fold"]))
        assert all(r[k] == old[k] for k in ("tracks", "withheld", "energy", "error"))
    assert not earlier
    for model, prior_model in (
        ("previous", "curved"),
        ("previous-linear", "linear"),
        ("previous-direct", "curved-direct"),
    ):
        folds = rows("signal-folds.csv", model)
        assert len(folds) == 40 * 5
        earlier = read_csv(published / "ablations/signal-folds.csv")
        previous = [
            {k: r[k] for k in folds[0]} for r in earlier if r["model"] == prior_model
        ]
        assert folds == previous
    scores = rows("synthetic-scans.csv", "previous")
    prior = [
        {k: r[k] for k in scores[0]}
        for r in read_csv(published / "synthetic-scans.csv")
        if r["fit"] == "temporal" and r["fit_amplitude"] == "variable"
    ]
    assert len(scores) == len(prior) == 384
    assert scores == prior


def test_measured_changes_and_sensitivity():
    details = read_csv(RESULTS / "measured-scans.csv")
    totals = read_csv(RESULTS / "measured.csv")
    assert len(totals) == 3 * 3 * len(report.COMPARISONS)
    for r in totals:
        subset = [
            s
            for s in details
            if all(s[k] == r[k] for k in ("target", "before", "after"))
            and r["subset"] in ("all", s["split"])
        ]
        assert len(subset) == len({s["experiment"] for s in subset}) == int(r["scans"])
        for k in (
            "eligible",
            "assigned_both",
            "hits_before",
            "hits_after",
            "gained",
            "lost",
        ):
            assert int(r[k]) == sum(int(s[k]) for s in subset)
        n = int(r["eligible"])
        changes = [int(s["hits_after"]) - int(s["hits_before"]) for s in subset]
        assert int(r["gained"]) - int(r["lost"]) == sum(changes)
        assert float(r["difference_pp"]) == pytest.approx(100 * sum(changes) / n)
        leave_out = [
            100 * (sum(changes) - change) / (n - int(s["eligible"]))
            for change, s in zip(changes, subset, strict=True)
        ]
        assert float(r["min_leave_one_out_pp"]) == pytest.approx(min(leave_out))
        assert float(r["max_leave_one_out_pp"]) == pytest.approx(max(leave_out))
        for axis in ("h", "n"):
            for stage in ("before", "after"):
                key = f"{axis}_mae_{stage}_hz"
                total = sum(float(s[key]) * int(s["assigned_both"]) for s in subset)
                assert float(r[key]) == pytest.approx(total / int(r["assigned_both"]))


@pytest.mark.parametrize(
    "dataset,filename,outputs",
    [
        ("signal", "signal-folds.csv", ("signal.csv", "signal-scans.csv")),
        ("full", "full-scans.csv", ("full.csv",)),
        ("synthetic", "synthetic-scans.csv", ("synthetic.csv",)),
        ("networks", "networks.csv", ("networks.csv",)),
    ],
)
def test_rebuild_published_tables(tmp_path, dataset, filename, outputs):
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    c = load_calibration()
    assert manifest["calibration"] == c.sha256
    models = report.report_models(dataset)
    plan = dict(
        cases=manifest["datasets"][dataset]["cases"],
        models=models,
        comparisons=[
            dict(before=a, after=b)
            for a, b in report.COMPARISONS
            if a in models and b in models
        ],
    )
    for model in models:
        folder = tmp_path / model
        folder.mkdir()
        write_csv(folder / "scores.csv", rows(filename, model))
    if dataset == "synthetic":
        summary.simulated(tmp_path, plan, tmp_path)
    elif dataset == "signal":
        report.signal_tables(tmp_path, plan, tmp_path)
    elif dataset == "networks":
        report.network_tables(tmp_path, plan, manifest["training"], tmp_path)
    else:
        report.full_tables(tmp_path, plan, c, tmp_path)
    for name in outputs:
        assert read_csv(tmp_path / name) == read_csv(RESULTS / name)


def test_proposals_use_the_same_first_fit_for_each_temporal_comparison():
    scans = read_csv(RESULTS / "proposal-scans.csv")
    assert len(scans) == 2 * 3 * 160
    inputs = {}
    for row in scans:
        key = row["detector"], row["experiment"], row["seed"]
        assert inputs.setdefault(key, row["inputs"]) == row["inputs"]
        kept = int(row["assigned"]) - int(row["ambiguous"]) - int(row["rejected"])
        assert int(row["kept"]) == kept
        assert 0 <= int(row["joint"]) <= int(row["complete"]) <= kept
    assert len(inputs) == 320
    totals = list(retraining_windows.summarize(scans))
    assert len(totals) == 6
    assert totals[0]["kept"] == 13930
    for row, saved in zip(totals, read_csv(RESULTS / "proposals.csv"), strict=True):
        assert {k: str(v) for k, v in row.items()} == saved


def test_score_filter_check_reproduces_the_original_hidden_folds():
    fields = ("model", "experiment", "fold")
    folds = {
        tuple(r[k] for k in fields): r for r in read_csv(RESULTS / "signal-folds.csv")
    }
    checks = read_csv(RESULTS / "detector-filter.csv")
    assert len({tuple(r[k] for k in fields) for r in checks}) == len(checks) == 400
    for row in checks:
        original = folds[tuple(row[k] for k in fields)]
        assert row["energy"] == original["energy"]
        assert row["retained"] == original["tracks"]
        assert row["error"] == original["error"]
        assert int(row["fitted"]) >= int(row["retained"])
        summed = sum(
            float(row[k]) for k in ("below_7_5", "from_7_5_to_8_5", "above_8_5")
        )
        assert summed == pytest.approx(float(row["error"]))


def test_published_training_settings_and_scores():
    record = json.loads((RESULTS / "manifest.json").read_text())
    calibration = load_calibration()
    for network in ("detector", "temporal"):
        histories = read_csv(RESULTS / f"{network}-history.csv")
        results = []
        for model in report.PRIMARY:
            run = record["training"][model][network]
            assert len(run["checkpoint"]) == 64
            metrics = run["metrics"]
            if model == "calibrated":
                assert metrics["calibration"]["sha256"] == calibration.sha256
            history = [r for r in histories if r["model"] == model]
            assert [int(r["step"]) for r in history] == list(range(500, 8001, 500))
            key, choose = ("f1", max) if network == "detector" else ("loss", min)
            best = choose(history, key=lambda r: float(r[key]))
            assert metrics["validation"]["step"] == int(best["step"])
            assert metrics["validation"][key] == float(best[key])
            results.append(metrics)
        for k in ("steps", "parameters", "batch_size", "train_seed", "test_seed"):
            assert results[0][k] == results[1][k]
    for row in read_csv(RESULTS / "networks.csv"):
        true, predicted, hits = (int(row[k]) for k in ("true", "predicted", "hits"))
        assert float(row["precision"]) == pytest.approx(hits / predicted)
        assert float(row["recall"]) == pytest.approx(hits / true)
        assert float(row["f1"]) == pytest.approx(2 * hits / (true + predicted))
