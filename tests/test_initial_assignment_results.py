"""Cross-check the replay against the archived fits, scans and reference counts."""

from pathlib import Path
from statistics import median

import pytest

from nmr_tracks.artifacts import read_csv

TABLES = Path("docs/results")
NEW = TABLES / "start-only"
EARLIER = TABLES / "improvement" / "both"
METHODS = ("previous", "balanced46-d:score30")


def test_starting_list_matches_the_earlier_measured_evaluation():
    positions = {
        (r["after"], r["target"]): r for r in read_csv(EARLIER / "positions.csv")
    }
    rows = read_csv(NEW / "measured.csv")
    assert len(rows) == 6
    for r in rows:
        old = positions[r["method"], r["target"]]
        assert r["matching"] == "start_only"
        assert r["eligible"] == old["eligible"]
        assert r["assigned"] == old["assigned_after"]
        assert r["within"] == old["hits_after"]
        # Earlier errors use only labels shared with the default fit.
        if old["assigned_both"] == r["assigned"]:
            for axis in ("h", "n"):
                assert float(r[axis + "_mae_hz"]) == pytest.approx(
                    float(old[axis + "_mae_after_hz"])
                )


@pytest.mark.parametrize(
    "method,expected_r,overlap,missed",
    [(METHODS[0], 0.942, 197, 12), (METHODS[1], 0.955, 199, 13)],
)
def test_ranking_uses_all_changing_scans(method, expected_r, overlap, missed):
    original = {
        r["experiment"]: r
        for r in read_csv(EARLIER / "coverage.csv")
        if r["method"] == method and r["control"] == "False"
    }
    rows = [r for r in read_csv(NEW / "rankings.csv") if r["method"] == method]
    assert len(rows) == len(original) == 24
    assert {r["experiment"] for r in rows} == set(original)
    for r in rows:
        old = original[r["experiment"]]
        for field in ("named", "eligible", "within"):
            assert r[field] == old[field]
        assert r["compared"] == old["assigned"]
        assert r["ambiguous_compared"] == old["ambiguous"]
        assert 0 <= int(r["ambiguous_within"]) <= int(r["ambiguous_compared"])
        assert r["predicted_top"] == r["reference_top"] == r["top_k"] == "10"
        assert int(r["top_overlap"]) + int(r["top_missed_at_start"]) <= 10
        assert int(r["top_overlap"]) + int(r["top_without_target"]) <= 10
    assert sum(int(r["listed"]) for r in rows) == 1518
    assert sum(int(r["top_overlap"]) for r in rows) == overlap
    assert sum(int(r["top_missed_at_start"]) for r in rows) == missed
    assert round(median(float(r["spearman_r"]) for r in rows), 3) == expected_r


def test_retrospective_comparison_is_reported_separately():
    assignments = {
        r["experiment"]: r["compared"]
        for r in read_csv(NEW / "rankings.csv")
        if r["method"] == "previous"
    }
    rows = read_csv(NEW / "gallery.csv")
    assert len(rows) == 24
    for r in rows:
        assert r["start_only"] == assignments[r["experiment"]]
        shared = int(r["shared"])
        assert int(r["retrospective"]) == shared + int(r["only_retrospective"])
        assert int(r["start_only"]) == shared + int(r["only_start"])
        assert 0 <= int(r["changed_track"]) <= shared
    assert sum(int(r["changed_track"]) for r in rows) == 17


def test_detector_metrics_use_the_original_inputs_and_checkpoints():
    old = {
        (r["model"], r["simulation"]): r
        for r in read_csv(TABLES / "retraining" / "networks.csv")
    }
    rows = read_csv(NEW / "networks.csv")
    assert len(rows) == len(old) == 6
    for r in rows:
        prior = old[r["model"], r["simulation"]]
        assert r["matching"] == "start_only"
        for k in ("inputs", "spectra", "true", "predicted", "threshold", "loss"):
            assert r[k] == prior[k]
        assert int(r["hits"]) <= int(prior["hits"])
        check_f1(r)


def check_f1(row):
    denom = int(row["true"]) + int(row["predicted"])
    assert float(row["f1"]) == pytest.approx(2 * int(row["hits"]) / denom)
