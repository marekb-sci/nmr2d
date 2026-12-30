"""Start-only matching, endpoint errors, duplicates, false positives and misses."""

import numpy as np
import pytest

from nmr_learning.metrics import Example, choose_threshold, match, score


def example(truth, predicted):
    return Example(
        np.array(truth).reshape(-1, 5),
        np.array(predicted).reshape(-1, 6),
        "linear",
        64,
        0.5,
    )


def test_one_prediction_cannot_explain_two_tracks():
    t = [20, 1, 21, 2, 15]
    scan = example([t, t], [[*t, 0.38]])
    stats = score([scan], 0.3)
    assert stats["true"] == 2 and stats["hits"] == stats["predicted"] == 1
    assert stats["f1"] == pytest.approx(2 / 3)
    assert stats["precision"] == 1 and stats["recall"] == 0.5


def test_detector_cannot_use_hot_endpoint_to_name_two_close_candidates():
    truth = [[5, 1, 10, 2, 8], [6, 1, 20, 2, 8]]
    predicted = [[5, 1, 20, 2, 8, 0.9], [6, 1, 10, 2, 8, 0.8]]
    result = score([example(truth, predicted)], 0.5)
    assert result["matching"] == "start_only"
    assert result["hits"] == 0


def test_match_maximizes_cardinality_before_distance():
    a, b = [4, 1, 4, 1, 10], [6.5, 1, 6.5, 1, 20]
    near_both, only_a = [4.1, 1, 4.1, 1, 10, 0.8], [2, 1, 2, 1, 20, 0.8]
    scan = example([a, b], [near_both, only_a])
    assert len(match(scan, 0.2)[2]) == 2


def test_threshold_and_zero_support():
    t = [10, -1, 20, 1, 2]
    control = example([], [[*t, 0.20]])
    scan = example([t], [[*t, 0.45]])
    chosen = choose_threshold([control, scan])
    assert 0.2 < chosen["threshold"] <= 0.45
    assert chosen["f1"] == 1
    assert score([control], 0.5)["hits"] == 0
    assert score([example([t], [])], 0.2)["recall"] == 0


@pytest.mark.parametrize("axis,error", [(0, 3.0), (1, 0.31), (2, 3.0), (3, 0.31)])
def test_both_nuclei_at_both_ends_must_pass(axis, error):
    t = [10, -1, 20, 1, 2]
    pred = [*t, 0.8]
    pred[axis] += error
    assert score([example([t], [pred])], 0.2)["hits"] == 0
