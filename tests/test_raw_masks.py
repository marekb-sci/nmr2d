"""Verify the additional checks with missing raw FT1 rows."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.robustness import raw_masks


@pytest.mark.parametrize("dtype", ["<f4", ">f4"])
def test_mask_precedes_noise_normalization_and_preserves_binary_header(tmp_path, dtype):
    from test_spectrum import write_ft1

    source = tmp_path / "test.ft1"
    original = write_ft1(source, dtype)
    pairs = len(original)
    mask = [0, 1, 5]
    payload = source.read_bytes()
    hidden = raw_masks.masked_bytes(payload, pairs, mask)
    assert hidden[:2048] == payload[:2048]
    view = np.frombuffer(hidden, dtype=dtype)[512:].reshape(pairs, 2, -1)
    expected = original.copy()
    expected[mask] = 0
    np.testing.assert_array_equal(view[:, 0] + 1j * view[:, 1], expected)
    assert source.read_bytes() == payload
    from nmr_tracks import read_ft1

    masked = tmp_path / "masked.ft1"
    masked.write_bytes(hidden)
    partial = read_ft1(masked, "rance-kay", h_range=(-4, 14))
    full = read_ft1(source, "rance-kay", h_range=(-4, 14))
    assert partial.noise != full.noise
    np.testing.assert_allclose(partial.signal * partial.noise, expected)


@pytest.mark.parametrize("pattern", raw_masks.PATTERNS)
def test_folds_always_exclude_existing_gaps(pattern):
    signal = np.ones((64, 10), dtype=complex)
    signal[[0, 12, 13, 61]] = 0
    seen = np.flatnonzero(np.any(signal, axis=1))
    inputs = SimpleNamespace(signal=signal)
    groups = list(raw_masks.groups(inputs, pattern))
    assert len(groups) == 5
    together = np.concatenate(groups)
    np.testing.assert_array_equal(np.sort(together), seen)
    assert np.array_equal(together, seen) == (pattern == "block")
    with pytest.raises(ValueError):
        list(raw_masks.groups(inputs, "missing"))


def test_summary_uses_paired_gains_and_separates_controls():
    from benchmarks.robustness.raw_report import summarize

    rows = []
    baseline = {}
    for scan, (a, b) in enumerate(((0.5, 0.6), (0.8, 0.85), (0.9, 0.83), (1.0, 0.8))):
        rows.append(
            dict(
                experiment=scan,
                previous=a,
                current=b,
                difference_pp=100 * (b - a),
                control=scan == 3,
            )
        )
        baseline[scan] = {"current": b + 0.001}
    moving, control = summarize({}, rows, baseline)
    assert moving["median_gain_pp"] == pytest.approx(5)
    assert moving["wins"] == 2
    assert moving["median_change_from_standard_pp"] == pytest.approx(-0.1)
    assert control["median_gain_pp"] == pytest.approx(-20)
    assert control["wins"] == 0


def test_only_insufficient_motion_triggers_the_automatic_fallback():
    def failed(spectrum, profile):
        if profile == "auto":
            return spectrum
        raise ValueError("Too little common displacement to infer the heating schedule")

    def unrelated(spectrum, profile):
        raise ValueError("Unrelated fit failure")

    assert raw_masks.partial_fit(failed, 12, "exponential") == (12, True)
    assert raw_masks.partial_fit(failed, 12, "cycle") == (12, True)
    assert raw_masks.partial_fit(failed, 12, "auto") == (12, False)
    with pytest.raises(ValueError, match="Too little"):
        raw_masks.partial_fit(failed, 12, "linear")
    with pytest.raises(ValueError, match="Unrelated"):
        raw_masks.partial_fit(unrelated, 12, "cycle")


def test_missing_blocks_separate_edges_from_interior_and_keep_negative_q():
    from benchmarks.robustness.raw_report import blocks

    def row(name, loss, control=False):
        return dict(
            experiment=name,
            control=str(control),
            error=str(loss),
            energy="10",
            fallback=str(name == "b"),
        )

    before = {
        ("a", 1): row("a", 8),
        ("b", 1): row("b", 9),
        ("a", 2): row("a", 3),
        ("c", 1): row("c", 1, True),
    }
    after = {**before, ("a", 1): row("a", 2), ("b", 1): row("b", 12)}
    first, control, inside, interior, total, _ = blocks({}, before, after)
    assert first["section"] == "1"
    assert first["scans"] == 2 and first["fallback"] == first["wins"] == 1
    assert first["current_pct"] == pytest.approx(30)
    assert first["median_gain_pp"] == pytest.approx(15)
    assert first["worst_scan"] == "b" and first["worst_pct"] == pytest.approx(-20)
    assert control["control"] and control["current_pct"] == pytest.approx(90)
    assert inside["section"] == "2" and inside["current_pct"] == pytest.approx(70)
    assert interior["section"] == "interior"
    assert interior["median_gain_pp"] == 0
    assert total["section"] == "all" and total["scans"] == 2
    assert total["current_pct"] == pytest.approx((75 - 20) / 2)


def test_block_interpolation_weights_the_missing_energy_within_each_scan():
    from benchmarks.robustness.raw_report import blocks

    def row(energy, loss):
        return dict(control="False", error=loss, energy=energy, fallback="False")

    before = {("a", 2): row(10, 4), ("a", 3): row(30, 20), ("a", 5): row(5, 2)}
    after = {**before, ("a", 3): row(30, 5), ("a", 5): row(5, 20)}
    rows = {r["section"]: r for r in blocks({}, before, after)}
    region = rows["interior"]
    assert region["scans"] == 1
    assert region["previous_pct"] == pytest.approx(40)
    assert region["current_pct"] == pytest.approx(77.5)
    assert region["p025_gain_pp"] == region["p975_gain_pp"] == pytest.approx(37.5)
    assert rows["all"]["median_gain_pp"] < 0
    for energy in (0, 29, np.nan):
        after["a", 3] = row(energy, 5)
        with pytest.raises(ValueError, match="Invalid block energy"):
            list(blocks({}, before, after))
