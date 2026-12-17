"""List parsing, one-to-one naming, and reference provenance."""

from pathlib import Path

import numpy as np
import pytest

from nmr_tracks import Result, Spectrum
from nmr_tracks.experiments import read_catalog, stable_lists
from nmr_tracks.references import assign, compare, endpoint_support, read_list
from nmr_tracks.validation import pair_within_gate


def test_partial_indexed_list(tmp_path):
    p = tmp_path / "partial.list"
    p.write_text(
        "Assignment w1 w2\n\n?-? 123.2 7.5\n1 V4N-H 117 8 300\nD5N-H 124 8.5\n"
    )
    assert read_list(p) == {"V4N-H": (8, 117), "D5N-H": (8.5, 124)}
    for line in ["D5N-H 128 9", "A6N-H nan 7", "K7N-H 112"]:
        p.write_text("D5N-H 124 8.5\n" + line)
        with pytest.raises(ValueError, match="line 2"):
            read_list(p)


def test_one_to_one_gate():
    # The first point can take either peak. Only one is available to the second.
    left = np.array([[0, 0], [1, 0], [5, 5]])
    right = np.array([[0.3, 0], [-0.9, 0]])
    row, col, _ = pair_within_gate(left, right, [1, 1])
    assert list(zip(row, col)) == [(0, 1), (1, 0)]
    np.testing.assert_array_equal(
        endpoint_support(np.array([[8, 120], [8.001, 120]]), np.array([[8, 120]])),
        [True, False],
    )
    assert not endpoint_support(left, np.empty((0, 2))).any()


def test_start_only_naming_and_all_outcomes():
    endpoints = np.array(
        [[8.000, 117, 8.050, 117.1], [8.010, 117, 8.120, 117.2], [8.5, 115, 8.7, 115]]
    )
    starts = {
        "a": (8.004, 117),
        "b": (8.010, 117),
        "c": (8.5, 115),
        "d": (9, 116),
        "e": (7, 171),
    }
    targets = {
        "a": (8.12, 117.2),
        "b": (8.12, 117.2),
        "d": (9.1, 116.1),
        "e": (7.12, 117.1),
        "extra": (7, 113),
    }
    matches = assign(endpoints, starts)
    assert matches["a"].index == 0
    assert matches["a"].ambiguous
    assert matches["b"].index == 1
    assert assign(endpoints[:, [0, 1, 0, 1]], starts) == matches
    assert assign(endpoints, {}) == {}
    assert assign(endpoints[:0], starts) == {}

    class Example:
        spectrum = Spectrum(np.ones((64, 400)), 10, 0.01, 117, 0.5, 2100, 0.5)
        paths = None
        at_fraction = Result.at_fraction

        @staticmethod
        def endpoints():
            return endpoints

    rows = list(compare(Example(), starts, targets, matches, 1.0))
    assert [r["status"] for r in rows] == [
        "outside_tolerance",
        "within",
        "missing_target",
        "unmatched",
        "outside_window",
        "missing_start",
    ]
    assert rows[0]["err_change_h"] == pytest.approx((8.05 - 8) - (8.12 - 8.004))
    middle = next(compare(Example(), starts, targets, matches, 0.5))
    assert middle["predicted_n"] == pytest.approx(117.05)


@pytest.mark.skipif(not Path("data/ETH").exists(), reason="ETH data not installed")
def test_catalog_and_corrected_reference_frame():
    experiments = read_catalog()
    assert len({e.name for e in experiments}) == len(experiments) == 29
    assert sum(e.control for e in experiments) == 10
    files = {e.path / "test.ft1" for e in experiments}
    gb3 = Path("data/ETH/GB3_VT")
    duplicate = gb3 / "linear_25_37.8_128pts.fid/test.ft1"
    original = gb3 / "linear_25_to_37.7_N128_slow.fid/test.ft1"
    assert duplicate.read_bytes() == original.read_bytes()
    assert files == set(Path("data/ETH").glob("*/*/test.ft1")) - {duplicate}
    for e in experiments:
        lists = stable_lists(e)
        assert e.start in lists and e.hot in lists
    for p in Path("data/ETH").glob("**/*_corrected_shift.list"):
        corrected = read_list(p)
        native = read_list(str(p).replace("_corrected_shift", ""))
        assert corrected.keys() == native.keys()
        for key in native:
            h, n = native[key]
            assert corrected[key] == pytest.approx((h - 0.00595 * 12.7, n))


def test_conventional_control_overlay_and_threshold():
    from nmr_tracks.references import stable_plane
    from nmr_tracks.viewer import stable_contours

    rows = np.arange(64)[:, None]
    columns = np.arange(80)
    line = 20 / (1 + ((columns - 42) / 1.8) ** 2)
    signal = np.exp(2j * np.pi * rows * 5 / 64) * line
    spectrum = Spectrum(signal, 9.0, 0.008, 117, 0.5, 2100, 0)
    plane = stable_plane(spectrum)
    h, n = spectrum.proton(42), spectrum.nitrogen(5)
    points = plane.maxima()
    assert np.min(np.linalg.norm(points - [h, n], axis=1)) < 0.03
    bands = stable_contours(plane)
    assert len(bands) == 4
    for level in bands:
        paths = [np.array(p).reshape(-1, 2) for p in level]
        assert any(
            p[:, 0].min() < h < p[:, 0].max() and p[:, 1].min() < n < p[:, 1].max()
            for p in paths
        )
