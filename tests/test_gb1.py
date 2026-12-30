"""Verify the second instrument's processing and reference conventions."""

import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from local_data import requires

from benchmarks.acquisitions import audit
from benchmarks.experimental import CONDITIONS
from benchmarks.gb1_checks import arguments, gain_score, plateau_scores, stepped_scan
from nmr_tracks import Result, Spectrum, read_ft1
from nmr_tracks.artifacts import read_csv
from nmr_tracks.experiments import GB1_ROOT, read_catalog, stable_lists
from nmr_tracks.spectrum import Calibration
from nmr_tracks.temperature import Schedule


def test_gb1_catalog_and_transforms():
    scans = read_catalog("gb1.csv", GB1_ROOT)
    assert read_catalog("gb1.csv") == scans
    assert len({exp.name for exp in scans}) == 11
    assert sum(exp.control for exp in scans) == 6
    for exp in scans:
        assert exp.hot - exp.start == (0 if exp.control else 5)
        assert exp.profile == ("linear" if exp.control else "exponential")
    if not GB1_ROOT.is_dir():
        pytest.skip("GB1 spectra not installed")
    assert read_catalog("gb1.csv", GB1_ROOT.parent) == scans
    rows = list(audit())
    assert [row["start_c"] for row in rows] == sorted(row["start_c"] for row in rows)
    assert [row["target_list_size"] for row in rows] == [56] * 7 + [54, 54, 49, 49]
    for row in rows:
        assert row["same_raw_fid_in_parent"] is not False
        assert row["relative_ft2_error"] < 1e-6
        assert row["sw_n_hz"] == 2100 and row["pairs"] == 64
        assert row["h_offset_ppm"] == pytest.approx(row["n_offset_ppm"])
    for exp in scans:
        native = read_ft1(exp.path, h_range=(-6, 15))
        shared = read_ft1(exp.path, carriers=exp.carriers, h_range=(-6, 15))
        assert native.delay == 0
        assert shared.n_carrier == pytest.approx(117.897)
        assert shared.proton(1024) == pytest.approx(4.773)
        assert shared.n_step * 64 == pytest.approx(2100 / 60.787)
        # Re-referencing also changes which columns are used to estimate noise.
        np.testing.assert_allclose(
            shared.signal * shared.noise, native.signal * native.noise
        )
        assert set(stable_lists(exp)) == {exp.start, exp.hot}


@requires("runs/publication/diagnostics/acquisitions.csv")
def test_gb1_acquisition_audit():
    path = Path("runs/publication/diagnostics/acquisitions.csv")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 11
    assert {row["same_raw_fid_in_parent"] for row in rows} == {"True"}
    assert max(float(row["relative_ft2_error"]) for row in rows) < 1e-6
    assert sum(float(row["first_point"]) == 0.7 for row in rows) == 1
    assert {float(row["h_offset_ppm"]) for row in rows} == {0, 0.048, 0.143}


def test_stepped_control_keeps_delay_and_both_quadratures():
    j = np.arange(11)
    scans = {
        t: Spectrum((t + 1j * j)[:, None], 9, 0.01, 117, 0.5, 2100, 0)
        for t in (35, 25, 30)
    }
    scan, source = stepped_scan(scans)
    np.testing.assert_array_equal(source, np.repeat([25, 30, 35], [4, 4, 3]))
    np.testing.assert_array_equal(scan.signal[:, 0], source + 1j * j)
    scans[30] = replace(scans[30], delay=0.5)
    with pytest.raises(ValueError, match="delay grids"):
        stepped_scan(scans)


def test_checks_include_missed_tracks_and_every_interior_increment():
    source = np.repeat([25, 30, 35], 4)
    fraction = (source - 25) / 10
    spectrum = Spectrum(np.ones((12, 150)), 9, 0.01, 117, 0.5, 2100, 0)
    schedule = Schedule(fraction, 0, np.zeros(12), 0, "provided")
    starts = {"A": (8.0, 117), "B": (8.5, 118)}
    paths = np.broadcast_to([8.0, 117], (1, 12, 2)).copy()
    fit = Result(
        spectrum,
        schedule,
        Calibration(),
        [SimpleNamespace(neural_score=0.9)],
        spectrum.signal,
        [np.ones(12)],
        paths=paths,
    )
    lists = {25: starts, 30: starts}
    (row,) = plateau_scores(fit, source, lists)
    assert row["eligible"] == 2 and row["within_all_increments"] == 1
    gain = np.linspace(1, 0.5, 12)
    altered = replace(fit, amplitudes=[gain], paths=paths.copy())
    assert gain_score(fit, altered, starts, gain)["positions_and_height_within"] == 1
    assert gain_score(fit, fit, starts, gain)["positions_and_height_within"] == 0
    weaker = replace(fit, peaks=[SimpleNamespace(neural_score=0.4)])
    (miss,) = plateau_scores(weaker, source, lists, confidence=0.4)
    (hit,) = plateau_scores(weaker, source, lists, confidence=0.3)
    assert miss["eligible"] == hit["eligible"] == 2
    assert miss["assigned"] == 0 and hit["within_all_increments"] == 1
    score = gain_score(weaker, altered, starts, gain, confidence=0.3)
    assert score["named"] == score["positions_and_height_within"] == 1
    assert gain_score(altered, weaker, starts, gain)["rematched"] == 0
    altered.paths[0, 7, 0] += 0.03
    (row,) = plateau_scores(altered, source, lists)
    assert row["within_all_increments"] == 0
    score = gain_score(fit, altered, starts, gain)
    assert score["rematched"] == 1 and score["positions_within"] == 0
    assert score["median_relative_height_rms"] == 0


def test_gb1_accepts_the_deployed_curved_fit_and_preserves_original_defaults():
    args, options = arguments([])
    assert not args.curved_variable and args.confidence == 0.5 and options == {}
    args, options = arguments(
        "--curved-variable --departure-ppm 0.002 0.0075 --adaptive-departure "
        "--score-threshold 0.46 --residual-threshold 0.15 --line-correction 0.06 "
        "--confidence 0.3".split()
    )
    assert args.curved_variable and args.confidence == 0.3
    assert options == dict(
        departure_ppm=(0.002, 0.0075),
        adaptive_departure=True,
        score_threshold=0.46,
        residual_threshold=0.15,
        line_correction=0.06,
    )


@pytest.mark.parametrize(
    "flags",
    [
        "--confidence nan",
        "--confidence 1",
        "--line-correction 0.1",
        "--workers 0",
        "--adaptive-departure",
    ],
)
def test_gb1_rejects_incompatible_fits(flags):
    with pytest.raises(SystemExit):
        arguments(flags.split())


@pytest.mark.parametrize("shape,height", CONDITIONS)
def test_gb1_check_uses_identical_scans_and_preserves_every_miss(shape, height):
    root = Path("docs/results")

    def select(file):
        return [
            r
            for r in read_csv(root / file)
            if (r["trajectory"], r["amplitude"]) == (shape, height)
        ]

    steps = select("stepped-controls.csv")
    assert len(steps) == 20
    assert len({(r["start_c"], r["hot_c"]) for r in steps}) == 10
    assert sum(int(r["eligible"]) for r in steps) == 1112
    for r in steps:
        assert float(r["start_c"]) < float(r["interior_c"]) < float(r["hot_c"])
        assert 0 < int(r["first_increment"]) < int(r["last_increment"]) < 63
        assert (
            0
            <= int(r["within_all_increments"])
            <= int(r["assigned"])
            <= int(r["eligible"])
        )
    gain = select("gain-recovery.csv")
    named = {
        r["experiment"]: r["named"]
        for r in select("scans.csv")
        if r["protein"] == "GB1" and r["target"] == "endpoint"
    }
    assert len(named) == len(gain) == 5
    for r in gain:
        assert r["named"] == named[r["experiment"]]
        assert 0 <= int(r["positions_and_height_within"]) <= int(r["positions_within"])
        assert int(r["positions_within"]) <= int(r["rematched"]) <= int(r["named"])
        assert float(r["median_relative_height_rms"]) >= 0
    recovered = sum(int(r["positions_and_height_within"]) for r in gain)
    if height == "constant":
        assert recovered == 0
    else:
        assert recovered == (258 if shape == "linear" else 259)
        assert all(float(r["median_relative_height_rms"]) < 0.10 for r in gain)
