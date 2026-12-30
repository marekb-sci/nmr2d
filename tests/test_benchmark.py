import numpy as np
import pytest

from benchmarks.endpoints import compare, match_tracks, simulate
from benchmarks.heating import assess, summarize
from nmr_tracks.temperature import infer_schedule


@pytest.mark.parametrize("profile", ["linear", "exponential", "cycle"])
@pytest.mark.parametrize("n", [64, 128])
def test_blind_full_scan_challenge(n, profile):
    s, truth, g = simulate(profile, n, "weak", 2381)
    assert truth.shape == (56, n, 2)
    assert not s.signal[5::11].any()
    assert truth[0, 0, 0] > truth[1, 0, 0]
    assert truth[0, g.argmax(), 0] < truth[1, g.argmax(), 0]
    schedule = infer_schedule(s.signal, profile)
    assert np.mean((schedule.fraction - g) ** 2) < 0.02
    assert compare(truth, truth[::-1])["f1"] == 1
    assert compare(truth, truth[:0])["hits"] == 0


def test_bad_middle_step_is_not_a_complete_trajectory():
    truth = np.array([[[8, 118], [8.05, 118.1], [8.1, 118.2]]])
    predicted = truth.copy()
    predicted[0, 1, 0] += 0.03
    assert compare(truth, predicted)["hits"] == 0
    assert compare(truth, np.vstack((truth, truth)))["precision"] == 0.5


def test_dwell_changes_the_phase_but_keeps_the_same_true_trajectory():
    a, first, g = simulate("linear", 64, "isolated", 3, 0)
    b, second, h = simulate("linear", 64, "isolated", 3, 0.5)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(g, h)
    assert not np.array_equal(a.signal, b.signal)


def test_gap_comparison_hides_equal_counts_from_identical_spectra():
    scans = [
        simulate("cycle", 64, "weak", 391, gaps=k)[0]
        for k in ("none", "random", "periodic")
    ]
    complete, random, periodic = [s.signal for s in scans]
    for partial in (random, periodic):
        mask = np.any(partial, axis=1)
        assert (~mask).sum() == 6
        np.testing.assert_array_equal(partial[mask], complete[mask])
    assert not np.array_equal(random, periodic)


def test_heating_rate_comparisons_keep_endpoints_and_change_early_motion():
    args = ("exponential", 128, "isolated", 8101)
    rapid, first, fast = simulate(*args, rise_pairs=4)
    slow, second, gradual = simulate(*args, rise_pairs=30)
    assert fast[5] == pytest.approx(1 - np.exp(-1))
    assert fast[5] > gradual[5]
    np.testing.assert_array_equal(first[:, [0, -1]], second[:, [0, -1]])
    # The amplitude is normalized over the scan, so even the signal at
    # identical endpoint coordinates can change with the heating curve.
    assert not np.array_equal(rapid.signal[5], slow.signal[5])
    _, small, _ = simulate(*args, rise_pairs=4, motion_scale=0.4)
    np.testing.assert_allclose(small - small[:, :1], 0.4 * (first - first[:, :1]))


def test_frozen_matching_keeps_starting_errors_in_motion_statistics():
    truth = np.array([[[8, 118], [8.05, 118.1], [8.1, 118.2]]])
    prediction = truth.copy()
    prediction[0, 0, 1] += 0.25
    stats = assess(truth, prediction)
    assert stats["hits"] == 0 and stats["hot_hits"] == 1
    assert stats["median_abs_error_delta_n"] == pytest.approx(0.25)
    assert stats["median_abs_delta_n"] == pytest.approx(0.20)
    assert assess(truth, truth[:0])["median_abs_error_delta_n"] is None


def test_crossing_paths_cannot_exchange_names_after_increment_zero():
    # Both starts pass the final tolerance for either label. Matching on later
    # samples would find two perfect endpoints and credit both wrong tracks.
    truth = np.array([[[8, 118], [8.2, 118]], [[8.01, 118], [7.8, 118]]])
    prediction = truth.copy()
    prediction[:, 1] = truth[::-1, 1]
    for paths in (truth, prediction):
        row, col = match_tracks(truth, paths)
        assert list(zip(row, col)) == [(0, 0), (1, 1)]
    stats = compare(truth, prediction)
    assert stats["assigned"] == 2 and stats["hits"] == 0
    heating = assess(truth, prediction)
    assert heating["hot_hits"] == heating["hits"] == 0
    assert heating["median_abs_error_delta_h"] == pytest.approx(0.4)
    (summary,) = summarize(
        [dict(heating, motion_scale=1, rise_pairs=4, schedule="inferred")]
    )
    assert summary["error_h"] == pytest.approx(0.4)


def test_correct_endpoint_cannot_rescue_an_unmatched_start():
    truth = np.array([[[8, 118], [8.05, 118.1]]])
    predicted = truth.copy()
    predicted[0, 0, 0] += 0.05
    stats = assess(truth, predicted)
    assert stats["assigned"] == stats["hot_hits"] == stats["hits"] == 0
    assert stats["median_abs_error_delta_h"] is None


def test_heating_summary_pools_counts_including_scans_without_hits():
    truth = np.array([[[8, 118], [8.05, 118.1], [8.1, 118.2]]])
    settings = dict(motion_scale=1.0, rise_pairs=4, schedule="inferred")
    rows = [settings | assess(truth, pred) for pred in (truth, truth[:0])]
    (result,) = summarize(rows)
    assert result["hot_f1"] == result["track_f1"] == pytest.approx(2 / 3)
    assert result["error_h"] == result["error_n"] == 0
