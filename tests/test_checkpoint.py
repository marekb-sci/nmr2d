"""Audit the delivered model, its actual validation history and held-out scores."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from local_data import detector, requires

from benchmarks.endpoints import compare, simulate
from nmr_tracks import estimate

ROOT = Path("learning")
WEIGHTS = ROOT / "detector.npz"
DIAGNOSTICS = Path("runs/publication/diagnostics")


@requires("learning/metrics.json", WEIGHTS)
def test_selection_and_independent_test_report():
    report = json.loads((ROOT / "metrics.json").read_text())
    seeds = {report[f"{split}_seed"] for split in ("train", "validation", "test")}
    assert len(seeds) == 3
    with (ROOT / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    best = max(history, key=lambda row: float(row["f1"]))
    assert int(history[-1]["step"]) == report["steps"]
    assert int(best["step"]) == report["validation"]["step"]
    with np.load(WEIGHTS, allow_pickle=False) as data:
        assert int(data["version"]) == 1
        assert (
            float(best["threshold"])
            == float(data["threshold"])
            == report["test"]["threshold"]
        )
        assert all(np.isfinite(data[name]).all() for name in data.files)
    overall = report["test"]
    assert overall["f1"] == pytest.approx(
        2 * overall["hits"] / (overall["true"] + overall["predicted"])
    )
    for key in ("test_by_profile", "test_by_length"):
        for field in ("hits", "true", "predicted", "spectra"):
            assert sum(item[field] for item in report[key].values()) == overall[field]


@pytest.mark.parametrize("profile", ["linear", "exponential", "cycle"])
@detector
def test_real_checkpoint_predicts_complete_tracks(profile):
    pytest.importorskip("torch")
    s, truth, _ = simulate(profile, 64, "isolated", seed=1209, delay=0)
    for direct in (True, False):
        result = estimate(s, profile, weights=WEIGHTS, neural_only=direct)
        for peak in result.peaks:
            threshold = (
                result.score_threshold
                if peak.detection_pass == 1
                else result.residual_threshold
            )
            assert peak.neural_score >= threshold - 1e-6
        stats = compare(truth, result.coordinates())
        assert stats["f1"] > 0.70


@detector
def test_supplying_the_same_fast_curve_preserves_the_neural_refinement():
    pytest.importorskip("torch")
    scan, _, _ = simulate("exponential", 64, "isolated", seed=1401, rise_pairs=6)
    inferred = estimate(scan, "exponential", weights=WEIGHTS)
    supplied = estimate(scan, fraction=inferred.schedule.fraction, weights=WEIGHTS)
    assert inferred.peaks and supplied.schedule.kind == "provided"
    np.testing.assert_array_equal(inferred.coordinates(), supplied.coordinates())


@requires(DIAGNOSTICS / "benchmark.csv", DIAGNOSTICS / "gaps.csv")
def test_full_scan_results_are_paired_across_methods_and_gap_conditions():
    def read(name):
        with (DIAGNOSTICS / name).open() as stream:
            return list(csv.DictReader(stream))

    paired = read("benchmark.csv")
    ablation = read("gaps.csv")
    assert len(paired) == len(ablation) == 108
    for data in (paired, ablation):
        cases = {}
        for record in data:
            key = record["seed"], record["delay"], record.get("gaps")
            case = cases.setdefault(key, {})
            case[record["method"]] = record
            t, p, h = (int(record[col]) for col in ("true", "predicted", "hits"))
            assert h <= min(t, p)
            assert float(record["f1"]) == pytest.approx(2 * h / (t + p))
        assert len(cases) == 36
        for group in cases.values():
            assert set(group) == {"physics", "neural", "neural_refined"}
            assert len({item["true"] for item in group.values()}) == 1
    with_gaps = [row for row in paired if row["regime"] == "weak"]
    repeated = [row for row in ablation if row["gaps"] == "periodic"]
    for row, repeat in zip(with_gaps, repeated, strict=True):
        assert all(
            row[field] == repeat[field]
            for field in ("method", "seed", "delay", "true", "hits", "predicted")
        )


@detector
def test_delivered_cnn_rejects_noise_with_missing_pairs():
    pytest.importorskip("torch")
    from nmr_tracks import Spectrum

    rng = np.random.default_rng(4113)
    z = rng.normal(size=(64, 240)) + 1j * rng.normal(size=(64, 240))
    z[5::11] = 0
    signal = Spectrum(z, 10, 0.00782, 117, 35 / 64, 2100, 0.5)
    assert not estimate(signal, weights=WEIGHTS, neural_only=True).peaks
    assert not estimate(signal, weights=WEIGHTS).peaks


@requires(DIAGNOSTICS / "heating.csv")
def test_heating_study_is_paired_across_motion_ranges_and_schedules():
    with (DIAGNOSTICS / "heating.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 140
    expected = {("", "supplied")}
    for rise in ("4", "11", "30"):
        expected.update({(rise, "inferred"), (rise, "supplied")})
    for scale in ("0.4", "1.0"):
        cases = {}
        for r in rows:
            if r["motion_scale"] != scale:
                continue
            case = cases.setdefault((r["seed"], r["delay"]), set())
            case.add((r["rise_pairs"], r["schedule"]))
            assert int(r["hits"]) <= int(r["hot_hits"]) <= int(r["true"]) == 76
            assert int(r["hot_hits"]) <= int(r["predicted"])
            if r["schedule"] == "supplied":
                assert float(r["fraction_rms"]) == 0
        assert len(cases) == 10 and all(case == expected for case in cases.values())


@pytest.mark.parametrize("profile", ["linear", "exponential", "cycle"])
@detector
def test_refinement_starts_from_the_same_first_pass_network_proposals(profile):
    pytest.importorskip("torch")
    spectrum, _, _ = simulate(profile, 64, "crowded", seed=2391)
    direct = estimate(spectrum, profile, weights=WEIGHTS, neural_only=True)
    refined = estimate(spectrum, profile, weights=WEIGHTS)
    original = {(peak.neural_score, *peak.params[:4]) for peak in direct.peaks}
    assert original and any(p.detection_pass == 1 for p in refined.peaks)
    for peak in refined.peaks:
        assert np.isfinite(peak.origin).all()
        assert peak.detection_pass in (1, 2)
        if peak.detection_pass == 1:
            assert (peak.neural_score, *peak.origin[:4]) in original
