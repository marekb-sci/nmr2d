"""Verify that summary tables compare the same observations and known paths."""

import pytest

from benchmarks.robustness import report, score


def test_coverage_counts_tracks_once_and_keeps_unlisted_predictions():
    summary = dict(
        experiment="a",
        target="endpoint",
        tracks=15,
        named=11,
        eligible=12,
        assigned=10,
        ambiguous=2,
        within=8,
    )
    rows = [
        (summary, []),
        (dict(summary, target="intermediate"), []),
        (dict(summary, target="control", experiment="b"), []),
    ]
    first, second = score.coverage(rows, "check")
    assert first["unnamed"] == 4
    assert first["named"] == 11 and first["assigned"] == 10
    assert not first["control"] and second["control"]
    assert second["split"] == "check"


def test_sensitivity_removes_whole_scans_including_all_intermediate_lists():
    positions = []
    for name, eligible, gains in (("a", 100, 4), ("b", 50, -1), ("c", 30, 2)):
        positions.append(
            dict(
                target="endpoint",
                experiment=name,
                eligible=eligible,
                hits_before=15,
                hits_after=15 + gains,
            )
        )
        if name != "c":
            positions.append(
                dict(
                    target="intermediate",
                    experiment=name,
                    eligible=2 * eligible,
                    hits_before=30,
                    hits_after=30 + 2 * gains,
                )
            )
    signal = [
        dict(experiment=name, difference_pp=delta, control=name == "d")
        for name, delta in zip("abcd", (1.0, -0.5, 0.1, 25.0), strict=True)
    ]
    values = report.sensitivity(positions, signal)
    assert values["recall_min_without_one_pp"] == pytest.approx((100 / 80 - 2) / 2)
    assert values["recall_max_without_one_pp"] == pytest.approx((600 / 130 + 4) / 2)
    assert values["q_min_without_one_pp"] == pytest.approx(-0.2)
    assert values["q_max_without_one_pp"] == pytest.approx(0.55)


def test_pooled_path_gains_require_equal_truth_and_use_counts():
    left = [
        dict(
            seed=1,
            inputs="a",
            condition="gaps",
            true=10,
            predicted=8,
            hits=6,
            height_hits=3,
        ),
        dict(
            seed=2,
            inputs="b",
            condition="gaps",
            true=20,
            predicted=15,
            hits=12,
            height_hits=5,
        ),
    ]
    right = [dict(left[0], predicted=10, hits=9), left[1]]
    (result,) = report.path_comparison(left, right)
    assert result["f1"] == pytest.approx(42 / 55)
    assert result["f1_gain_pp"] == pytest.approx(100 * (42 / 55 - 36 / 53))
    assert result["unmatched"] == 4
    assert (result["improved"], result["tied"], result["worse"]) == (1, 1, 0)
    for field in ("seed", "inputs", "condition", "true"):
        changed = dict(right[0], **{field: "different"})
        with pytest.raises(ValueError, match="Unpaired"):
            list(report.path_comparison(left, [changed, right[1]]))


def test_centered_correlation_removes_between_list_motion():
    records = [
        dict(experiment="P/x", target_c=t, gt_n_hz=t + d, predicted_n_hz=t - d)
        for t in (10, 30)
        for d in (-1, 1)
    ]
    error = report.accuracy(records, "n")
    assert error["r"] > 0.9
    assert error["centered_r"] == pytest.approx(-1)
    assert error["mae_hz"] == error["p95_hz"] == 2
    assert report.accuracy([], "h")["centered_r"] is None


def test_tolerance_diagnostic_retains_misses_and_fixes_displacement_support():
    from collections import defaultdict
    from types import SimpleNamespace

    matched = dict(
        experiment="GB1/x",
        target_c=35,
        track=1,
        err_h=0.01,
        err_n=0.15,
        gt_h_hz=3,
        gt_n_hz=6,
        predicted_h_hz=3,
        predicted_n_hz=7,
    )
    a = ("endpoint", "GB1/x", 35, "A")
    b = (*a[:3], "B")
    before = SimpleNamespace(method="previous", pairs={a: matched, b: dict(track=None)})
    after = SimpleNamespace(
        method="test",
        pairs={a: dict(matched, err_n=0.075), b: dict(matched, predicted_n_hz=20)},
    )
    results = defaultdict(list)
    report.diagnostics(before, after, results)
    rates = {r["scale"]: r for r in results["tolerances"] if r["protein"] == "GB1"}
    assert rates[0.5]["hits_before"] == 0
    assert rates[0.5]["hits_after"] == 1
    assert rates[1]["hits_before"] == 1
    assert rates[1]["hits_after"] == rates[1]["eligible"] == 2
    assert rates[2]["hits_before"] == 1
    nitrogens = [r for r in results["shifts"] if r["axis"] == "n"]
    assert {r["protein"] for r in nitrogens} == {"all", "GB1"}
    assert all(r["assigned_both"] == r["mae_hz_after"] == 1 for r in nitrogens)
