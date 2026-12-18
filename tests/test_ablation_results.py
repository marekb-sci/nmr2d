"""Recompute the component comparisons using the distributable tables alone."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from ablations import design, summary
from nmr_tracks.artifacts import read_csv, write_csv

RESULTS = Path("docs/results")
STUDY = RESULTS / "ablations"


def manifest(dataset):
    plan = json.loads((STUDY / f"{dataset}-design.json").read_text())
    summary.check_design(plan)
    assert plan["dataset"] == dataset
    assert len(plan["models"]) == 11
    # New pairs can be added without changing the set evaluated in the paper.
    assert len(plan["comparisons"]) == 9
    for pair in plan["comparisons"]:
        assert pair in design.comparisons([pair["study"]])
    for name, settings in plan["models"].items():
        assert design.Fit(**settings["fit"]) == design.FITS[name]
    assert all(len(value) == 64 for value in plan["code"].values())
    return plan


def test_held_out_signal_and_simulations_use_the_same_study_as_measured_endpoints():
    measured = manifest("measured")
    signal = manifest("signal")
    simulated = manifest("synthetic")
    assert signal["inputs"].items() <= measured["inputs"].items()
    assert len(signal["inputs"]) == 42  # 40 spectra and two catalogs
    assert simulated["inputs"] == {}
    for plan in (signal, simulated):
        assert plan["code"] == measured["code"]
        assert plan["comparisons"] == measured["comparisons"]
        for name, reference in measured["models"].items():
            fitted = plan["models"][name]
            assert fitted["fit"] == reference["fit"]
            assert fitted["checkpoints"] == reference["checkpoints"]


def test_measured_ablations_agree_with_primary_and_analytical_results():
    plan = manifest("measured")
    inputs = read_csv(RESULTS / "inputs.csv")
    digests = set(plan["inputs"].values())
    assert all(row["sha256"] in digests for row in inputs)
    for model in plan["models"].values():
        for network, checksum in model["checkpoints"].items():
            assert {r[network] for r in inputs} == {checksum}

    original = defaultdict(Counter)
    for table, suffix in (("scans", ""), ("analytical", "-analytical")):
        for r in read_csv(RESULTS / f"{table}.csv"):
            if r["amplitude"] == "variable":
                assert {r["gt_sha256"], r["start_sha256"]} <= digests
                key = r["trajectory"] + suffix, r["experiment"], r["target"]
                original[key].update(
                    {k: int(r[k]) for k in ("within", "eligible", "assigned")}
                )

    scans = read_csv(STUDY / "measured-scans.csv")
    assert len(scans) == 11 * (24 + 14 + 16)
    for r in scans:
        assert int(r["hits_after"]) - int(r["hits_before"]) == int(r["gained"]) - int(
            r["lost"]
        )
        if r["assignments"] == "frozen":
            assert r["after"].endswith("-fixed")
            assert r["assigned_before"] == r["assigned_after"] == r["assigned_both"]
            assert r["lost_to_unmatched"] == r["gained_from_unmatched"] == "0"
        for side in ("before", "after"):
            key = r[side], r["experiment"], r["target"]
            if key in original:
                ref = original[key]
                assert int(r["hits_" + side]) == ref["within"]
                assert int(r["eligible"]) == ref["eligible"]
                assert int(r["assigned_" + side]) == ref["assigned"]


def test_pooled_hit_counts_and_sensitivity_match_the_scan_table():
    rows = read_csv(STUDY / "measured.csv")
    scans = read_csv(STUDY / "measured-scans.csv")
    group = ("before", "after", "assignments", "target")
    assert len(rows) == len({tuple(r[k] for k in group) for r in rows}) == 33
    for pooled in rows:
        members = [r for r in scans if all(r[k] == pooled[k] for k in group)]
        assert (
            len(members)
            == int(pooled["scans"])
            == len({s["experiment"] for s in members})
        )
        for key in (
            "eligible",
            "hits_before",
            "hits_after",
            "gained",
            "lost",
            "assigned_before",
            "assigned_after",
            "assigned_both",
            "gained_from_unmatched",
            "lost_to_unmatched",
        ):
            assert sum(int(r[key]) for r in members) == int(pooled[key])
        for axis in ("h", "n"):
            for side in ("before", "after"):
                key = f"{axis}_mae_{side}_hz"
                total = sum(float(r[key]) * int(r["assigned_both"]) for r in members)
                assert total / int(pooled["assigned_both"]) == pytest.approx(
                    float(pooled[key])
                )
        deltas = [int(r["gained"]) - int(r["lost"]) for r in members]
        assert int(pooled["won"]) == sum(x > 0 for x in deltas)
        assert int(pooled["lost_scans"]) == sum(x < 0 for x in deltas)
        assert int(pooled["tied"]) == deltas.count(0)
        n = int(pooled["eligible"])
        assert 100 * sum(deltas) / n == pytest.approx(float(pooled["difference_pp"]))
        sensitivity = [
            100 * (sum(deltas) - d) / (n - int(r["eligible"]))
            for r, d in zip(members, deltas, strict=True)
        ]
        for key, func in (("min", min), ("max", max)):
            assert func(sensitivity) == pytest.approx(
                float(pooled[key + "_leave_one_out_pp"])
            )


@pytest.mark.parametrize(
    ("dataset", "detail", "rebuild", "rows_per_model"),
    [
        ("synthetic", "scans", summary.simulated, 384),
        ("signal", "folds", summary.signal, 200),
    ],
)
def test_rebuild_ablations_from_distributed_scores(
    tmp_path, dataset, detail, rebuild, rows_per_model
):
    plan = manifest(dataset)
    table = f"{dataset}-{detail}.csv"
    scores = defaultdict(list)
    for row in read_csv(STUDY / table):
        scores[row.pop("model")].append(row)
    assert scores.keys() == plan["models"].keys()
    for name, rows in scores.items():
        assert len(rows) == rows_per_model
        folder = tmp_path / name
        folder.mkdir()
        write_csv(folder / "scores.csv", rows)
    rebuild(tmp_path, plan, tmp_path)
    for filename in (table, dataset + ".csv"):
        assert (tmp_path / filename).read_bytes() == (STUDY / filename).read_bytes()

    # The shared variable-height models used in the primary study were refit
    # independently. Compare all outcomes, including individual hidden folds.
    primary = read_csv(RESULTS / table)
    if dataset == "synthetic":
        for name, label in (
            ("linear", "linear"),
            ("curved", "temporal"),
            ("curved-spline", "spline"),
        ):
            runs = [
                r
                for r in primary
                if r["fit"] == label and r["fit_amplitude"] == "variable"
            ]
            for row, reference in zip(scores[name], runs, strict=True):
                assert row == {k: reference[k] for k in row}
    else:
        original = {
            (r["experiment"], r["fold"], r["trajectory"]): r
            for r in primary
            if r["amplitude"] == "variable"
        }
        for name in ("linear", "curved"):
            for row in scores[name]:
                reference = original[row["experiment"], row["fold"], name]
                for field in ("withheld", "energy", "error", "tracks"):
                    assert row[field] == reference[field]


def test_endpoint_correlations_use_the_same_unmodified_names_for_both_sides():
    shifts = read_csv(STUDY / "frozen-shifts.csv")
    keys = {(r["before"], r["experiment"], r["track"]) for r in shifts}
    assert len(shifts) == len(keys) == 2852
    for table in ("measured", "measured-scans"):
        for r in read_csv(STUDY / f"{table}.csv"):
            if r["target"] != "endpoint" or r["assignments"] != "frozen":
                continue
            group = [
                s
                for s in shifts
                if r["before"] == s["before"]
                and r.get("experiment", s["experiment"]) == s["experiment"]
            ]
            assert len(group) == int(r["assigned_both"])
            for axis in ("h", "n"):
                actual = np.array([float(s[f"gt_{axis}_hz"]) for s in group])
                for side in ("before", "after"):
                    fitted = np.array([float(s[f"{side}_{axis}_hz"]) for s in group])
                    mae = np.mean(np.abs(actual - fitted))
                    pearson = np.corrcoef(actual, fitted)[0, 1]
                    assert mae == pytest.approx(float(r[f"{axis}_mae_{side}_hz"]))
                    assert pearson == pytest.approx(
                        float(r[f"{axis}_pearson_r_{side}"])
                    )
