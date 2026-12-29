"""Reproduce the simulation report from its numerical tables without local data."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from benchmarks.fidelity import CHECKS, compare_starting_information, summarize
from benchmarks.generate import catalog
from nmr_tracks.artifacts import read_csv

RESULTS = Path("docs/results/simulation")


def assert_summary_matches(actual, expected):
    assert actual.keys() == expected.keys()
    for field, value in actual.items():
        if isinstance(value, str):
            assert value == expected[field]
        else:
            assert value == pytest.approx(float(expected[field]), abs=1e-10)


@pytest.mark.parametrize(
    "source,summary,repeats,metrics",
    [
        ("scans", "fidelity", 16, 21),
        ("background-scans", "background", 16, 6),
        ("window-scans", "windows", 4, 8),
    ],
)
def test_complete_paired_report(source, summary, repeats, metrics):
    rows = read_csv(RESULTS / f"{source}.csv")
    settings = {e.name: p for e, p in catalog()}
    assert len(settings) == 40
    assert len(CHECKS) == 19 and CHECKS < set(settings)
    assert {r["experiment"] for r in rows} == set(settings)
    intervals = source == "scans"
    baseline = "no_transient" if summary == "background" else "legacy"
    variants = {baseline, "calibrated"}
    if summary == "fidelity":
        variants.update({"initial", "no_transient", "anchored"})
    if summary == "windows":
        variants.update({"listed", "fitted"})
    assert len(rows) == 40 * (1 + repeats * len(variants))
    for experiment in settings:
        group = [r for r in rows if r["experiment"] == experiment]
        split = "check" if experiment in CHECKS else "development"
        assert all(r["split"] == split for r in group)
        assert len([r for r in group if r["source"] == "measured"]) == 1
        seeds = {r["seed"] for r in group if r["seed"]}
        assert len(seeds) == repeats
        for seed in seeds:
            assert {r["source"] for r in group if r["seed"] == seed} == variants

    rebuilt = list(summarize(rows, intervals=intervals, baseline=baseline))
    saved = read_csv(RESULTS / f"{summary}.csv")
    assert len(rebuilt) == len(saved) == 2 * metrics
    for actual, expected in zip(rebuilt, saved, strict=True):
        assert_summary_matches(actual, expected)


def test_report_distinguishes_optional_lists_and_tail_error():
    rows = read_csv(RESULTS / "fidelity.csv")
    check = {r["metric"]: r for r in rows if r["split"] == "check"}
    assert all(
        float(r["calibrated_mae"]) < float(r["legacy_mae"]) for r in check.values()
    )
    sensitive = {
        key for key, r in check.items() if float(r["min_leave_one_out_gain"]) <= 0
    }
    assert sensitive == {"noise_q999", "noise_rows"}
    assert float(check["noise_q999"]["initial_mae"]) > float(
        check["noise_q999"]["legacy_mae"]
    )
    assert (
        sum(
            float(r["calibrated_crps"]) < float(r["legacy_crps"])
            for r in check.values()
            if r["legacy_crps"]
        )
        == 18
    )
    power = check["power_sliced_hz"]
    assert int(power["improved_scans"]) == int(power["anchored_improved_scans"]) == 19
    assert not power["calibrated_covered"]
    assert check["late_early"]["calibrated_covered"] == "9"
    for r in read_csv(RESULTS / "windows.csv"):
        if r["split"] == "check":
            assert float(r["min_leave_one_out_gain"]) > 0
    background = {
        r["metric"]: r
        for r in read_csv(RESULTS / "background.csv")
        if r["split"] == "check"
    }
    assert int(background["first_difference"]["improved_scans"]) == 19
    assert float(background["high_q999"]["calibrated_mae"]) > float(
        background["high_q999"]["no_transient_mae"]
    )


def test_stable_spectrum_comparison_is_paired_and_excludes_all_control_targets():
    rows = read_csv(RESULTS / "scans.csv")
    extra = read_csv(RESULTS / "conditioned-scans.csv")
    moving = {e.name for e, _ in catalog() if not e.control}
    pairs = {
        (r["experiment"], r["seed"])
        for r in rows
        if r["experiment"] in moving and r["source"] == "anchored"
    }
    assert len(extra) == len(pairs) == 24 * 16
    assert {(r["experiment"], r["seed"]) for r in extra} == pairs
    assert all(
        r["source"] == "conditioned" and r["profile"] != "control" for r in extra
    )

    rebuilt = list(compare_starting_information(rows, extra))
    saved = read_csv(RESULTS / "conditioned.csv")
    assert len(rebuilt) == len(saved) == 42
    for actual, expected in zip(rebuilt, saved, strict=True):
        assert_summary_matches(actual, expected)
        if actual["metric"] == "power_sliced_hz":
            assert actual["improved_scans"] == actual["scans"]
            assert actual["min_leave_one_out_gain"] > 0


def test_matched_counts_and_stable_line_diagnostics():
    rows = read_csv(RESULTS / "matching.csv")
    assert len(rows) == len({r["seed"] for r in rows}) == 160
    assert set(Counter(r["experiment"] for r in rows).values()) == {4}
    for r in rows:
        assert int(r["assigned"]) <= min(int(r["peaks"]), int(r["candidates"]))
        assert int(r["assigned"]) == sum(
            int(r[k]) for k in ("ambiguous", "rejected", "kept")
        )
        assert 0 < int(r["named"]) <= int(r["kept"])
    assert sum(int(r["kept"]) for r in rows) == 13930
    assert sum(int(r["named"]) for r in rows) == 9443
    lines = read_csv(RESULTS / "lines.csv")
    assert len(lines) == 60
    assert (
        sum(float(r["processed_error"]) < float(r["mixture_error"]) for r in lines)
        == 53
    )
    assert np.min([float(r["rank_fraction"]) for r in lines]) >= 0.9
