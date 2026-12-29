"""Verify intervention boundaries, candidate identity and matched study design."""

import json
import shlex
import subprocess
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest
from local_data import detector
from test_cli import invoke, write_acquisition
from test_trajectories import single_peak
from test_workflow import panel

import view
from ablations import design, training
from ablations.__main__ import main
from ablations.run import command, output_hashes, verify
from nmr_learning.colab import SNAPSHOT
from nmr_tracks import estimate
from nmr_tracks.artifacts import read_csv
from nmr_tracks.curves import CurveModel, position_count
from nmr_tracks.detection import Seed
from nmr_tracks.fit import Model, Trace
from nmr_tracks.reconstruct import fitted_signal
from nmr_tracks.temperature import infer_schedule


def test_one_factor_and_a_shared_baseline(monkeypatch, capsys):
    main(["plan"])
    output = capsys.readouterr().out
    for study in ("optimization", "features", "size", "points", "detector", "temporal"):
        assert study in output
    pairs = list(design.comparisons(["optimization", "points", "points"]))
    assert pairs == list(design.comparisons(["optimization", "points"]))
    assert len(design.models(pairs)) < 2 * len(pairs)
    assert {"linear", "curved", "curved-k6", "curved-k24"} <= design.models(
        pairs
    ).keys()
    for pair in pairs:
        assert pair["factor"] in {"optimization", "position_points"}
    confounded = replace(design.CURVED, detector_width=32, position_points=6)
    monkeypatch.setitem(design.FITS, "curved-k6", confounded)
    with pytest.raises(ValueError, match="differ"):
        list(design.comparisons(["points"]))


def test_extra_position_resolution_reuses_the_existing_baseline(monkeypatch):
    prior = list(design.comparisons(["points"]))
    monkeypatch.setitem(
        design.FITS, "curved-k12", replace(design.CURVED, position_points=12)
    )
    extra = [*design.STUDIES["points"], ("curved", "curved-k12")]
    monkeypatch.setitem(design.STUDIES, "points", extra)
    extended = list(design.comparisons(["points"]))
    assert extended[:-1] == prior
    assert extended[-1]["factor"] == "position_points"
    assert design.models(extended).keys() - design.models(prior).keys() == {
        "curved-k12"
    }
    assert design.FITS["curved-k12"].flags()[-2:] == ["--position-points", "12"]


def test_matched_jobs_are_prepared_offline_once(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("Preparation must not invoke Colab")

    monkeypatch.setattr(subprocess, "run", offline)
    main(["prepare", "--out", str(tmp_path), "--replicate", "2"])
    launches = read_csv(tmp_path / "launches.csv")
    assert len(launches) == len({row["job"] for row in launches}) == 7
    for row in launches:
        folder = tmp_path / row["job"]
        command = shlex.split(row["command"])
        assert command[:5] == ["uv", "run", "--locked", "python", "train.py"]
        assert "--prepare-only" not in command
        launch = (folder / "run.py").read_text()
        assert "'--width', '" + command[command.index("--width") + 1] + "'" in launch
        if row["job"].startswith("detector"):
            assert "'--seed', '15221'" in launch
            assert (
                "'--features', '" + command[command.index("--features") + 1] + "'"
                in launch
            )
        else:
            assert "'--seed', '29651'" in launch and "--features" not in launch
        with ZipFile(folder / "source.zip") as source:
            assert "nmr_learning/features.py" in source.namelist()
            assert all(
                p == SNAPSHOT or (p.startswith("nmr_learning/") and p.endswith(".py"))
                for p in source.namelist()
            )


def test_training_variants_cannot_fall_back_to_existing_weights(tmp_path):
    with pytest.raises(ValueError, match="matched checkpoint"):
        command(design.MATCHED, None, 0, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        training.jobs(design.MATCHED, -1)
    job = training.jobs(design.FITS["detector-32"], 0)["--weights"]
    folder = tmp_path / job.name
    folder.mkdir()
    (folder / "metrics.json").write_text(json.dumps({**job.settings, "width": 64}))
    with pytest.raises(ValueError, match="width"):
        job.checkpoint(tmp_path)


@pytest.mark.parametrize("pairs", (64, 128))
def test_position_points_do_not_change_time_or_height_basis(pairs):
    scan, _, _, g = single_peak(length=pairs)
    model = Model(scan, infer_schedule(scan.signal, fraction=g))
    standard = CurveModel(model)
    k = 10 if pairs == 64 else 17
    assert position_count(pairs) == k
    for count in (4, 6, k, 24):
        fit = CurveModel(model, position_points=count)
        assert fit.position.shape == (pairs, count)
        np.testing.assert_allclose(fit.position.sum(axis=1), 1)
        np.testing.assert_array_equal(fit.intensity, standard.intensity)
        if count == k:
            np.testing.assert_array_equal(fit.position, standard.position)
    for count in (0, 3, 5.2, pairs + 1):
        with pytest.raises(ValueError, match="control points"):
            position_count(pairs, count)


def test_control_count_round_trip(tmp_path):
    write_acquisition(tmp_path, 30)
    raw = invoke(tmp_path, "--physics", "--position-points", "6")
    assert raw.meta["position_points"] == 6
    assert len(raw.tracks[0]["h"]) == 64
    html = tmp_path / "viewer"
    view.main([str(tmp_path / "raw"), "--out", str(html)])
    assert panel(html)["meta"]["position_points"] == 6


@detector
def test_detection_score_and_departure_scales_are_reproducible(tmp_path):
    pytest.importorskip("torch")
    write_acquisition(tmp_path, 30)
    raw = invoke(
        tmp_path,
        "--no-temporal",
        "--score-threshold",
        "0.4",
        "--residual-threshold",
        "0.15",
        "--departure-ppm",
        "0",
        "0.015",
        "--adaptive-departure",
        "--line-correction",
        "0.06",
        "--confidence",
        "0.3",
    )
    html = tmp_path / "viewer"
    view.main([str(tmp_path / "raw"), "--out", str(html)])
    for settings in (raw.meta, panel(html)["meta"]):
        assert settings["departure_ppm"] == [0, 0.015]
        assert settings["adaptive_departure"] is True
        assert settings["line_correction"] == 0.06
        assert settings["score_threshold"] == 0.4
        assert settings["residual_threshold"] == 0.15
        assert settings["confidence"] == 0.3


@pytest.mark.parametrize(
    "flags",
    [
        ["--no-temporal", "--trajectory", "linear"],
        ["--no-temporal", "--trajectory-weights", "unused"],
        ["--no-temporal", "--fixed-candidates"],
        ["--fixed-candidates", "--physics"],
        ["--fixed-candidates", "--amplitude", "constant"],
        ["--fixed-candidates", "--neural-only"],
        ["--position-points", "3", "--physics"],
        ["--position-points", "8", "--trajectory", "linear"],
        ["--position-points", "8", "--neural-only"],
        ["--score-threshold", "0.4", "--physics"],
        ["--score-threshold", "nan"],
        ["--residual-threshold", "0.4", "--fixed-candidates"],
        ["--residual-threshold", "0.4", "--neural-only"],
        ["--residual-threshold", "0.4", "--physics"],
        ["--residual-threshold", "1.1"],
        ["--adaptive-departure"],
        ["--line-correction", "nan"],
        ["--line-correction", "0.06", "--neural-only"],
        ["--line-correction", "0.06", "--trajectory", "linear"],
        ["--departure-ppm", "0", "0.01", "--trajectory", "linear"],
        ["--departure-ppm", "0", "0.01", "--neural-only"],
    ],
)
def test_incompatible_ablations_fail(tmp_path, flags):
    write_acquisition(tmp_path, 30)
    with pytest.raises(SystemExit) as exc:
        invoke(tmp_path, *flags)
    assert exc.value.code == 2


@pytest.mark.parametrize("curved", [False, True])
def test_fixed_candidate_optimizer_reuses_neural_output_and_preserves_ids(
    monkeypatch, curved
):
    scan, _, _, g = single_peak(0, gaps=True)
    # A weak, spurious peak first makes strength sorting and pruning detectable.
    seeds = [Seed(27, 21, 0.6, 0.65, 1, 0.65), Seed(81.3, 69.5, 1.86, 2.08, 24, 0.97)]
    calls = []

    def detect(spectrum, schedule, weights, threshold):
        calls.append(threshold)
        return seeds, threshold or 0.57

    def temporal(model, peaks, weights, residual=None):
        assert residual is None
        for p in peaks:
            p.proposal = Trace(
                model.mix @ p.params[:2],
                model.mix @ p.params[2:4],
                model.basis @ p.coefficients,
            )

    monkeypatch.setattr("nmr_tracks.neural.detect", detect)
    monkeypatch.setattr("nmr_tracks.neural.predict_curves", temporal)
    options = dict(
        weights="detector",
        trajectory_weights="temporal" if curved else None,
        fraction=g,
    )
    direct = estimate(scan, neural_only=True, **options)
    fitted = estimate(scan, fixed_candidates=True, **options)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert [p.neural_score for p in fitted.peaks] == [0.65, 0.97]
    assert len(fitted.peaks) == len(direct.peaks)
    for a, b in zip(direct.peaks, fitted.peaks, strict=True):
        np.testing.assert_array_equal(a.origin, b.origin)
    if curved:
        np.testing.assert_array_equal(direct.network_traces(), fitted.network_traces())
    assert fitted.method == ("temporal_fixed" if curved else "neural_fixed")
    ids = [{"track": 1}, {"track": 2}]
    keep = scan.signal.any(axis=1)

    def error(result):
        return np.linalg.norm((scan.signal - fitted_signal(result, ids))[keep])

    assert error(fitted) < error(direct)


def test_incomplete_or_edited_results_are_detected(tmp_path):
    scores = tmp_path / "scores.csv"
    scores.write_text("test\n1\n")
    (tmp_path / "completed.json").write_text(json.dumps(output_hashes(tmp_path)))
    verify(tmp_path)
    scores.write_text("test\n2\n")
    with pytest.raises(ValueError, match="Changed or incomplete"):
        verify(tmp_path)


@detector
def test_detector_spline_without_temporal_net(tmp_path):
    pytest.importorskip("torch")
    write_acquisition(tmp_path, 30)
    raw = invoke(tmp_path, "--no-temporal", "--position-points", "6")
    assert raw.meta["method"] == "neural_flexible"
    assert set(raw.meta["checkpoints"]) == {"detector"}
    assert raw.meta["trajectory"] == "curved"
    assert len(raw.tracks[0]["h"]) == 64
