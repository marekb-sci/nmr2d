"""Verify that summary tables compare the same observations and known paths."""

import pytest

from benchmarks.robustness import report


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
