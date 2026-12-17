"""Verify that the acquisition can determine more than the endpoints."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import voigt_profile

from nmr_tracks import Spectrum, estimate
from nmr_tracks.experiments import Experiment
from nmr_tracks.fit import Model
from nmr_tracks.tables import summarize, write_tables
from nmr_tracks.validation import validate_signal
from nmr_tracks.viewer import panel, write_viewer

MODELS = dict(
    weights=Path("learning/detector.npz"),
    trajectory_weights=Path("learning/temporal/trajectory.npz"),
)


def single_peak(bend=1, length=64, *, shape="recovery", gaps=False, cycle=False):
    """A Voigt line with equal endpoints across bends and independent amplitude."""
    j = np.arange(length)
    t = j / (length - 1)
    g = np.sin(np.pi * t) ** 2 if cycle else t
    x = 81 - 12 * g + 2.4 * bend * np.sin(2 * np.pi * t)
    f = 118 + 0.12 * g + 0.105 * bend * np.sin(np.pi * t)
    a = (
        30
        * {
            "recovery": 1 - 0.73 * np.sin(np.pi * t) ** 4,
            "growth": 0.45 + 1.4 * t**2,
            "decay": np.exp(-1.6 * t),
        }[shape]
    )
    phase = 2 * np.pi * (j + 0.5) * (f - 117) / 35 + 0.02
    offset = np.arange(140) - x[:, None]
    profile = voigt_profile(offset, 1.08, 0.72) / voigt_profile(0, 1.08, 0.72)
    rng = np.random.default_rng(5)
    z = (a * np.exp(1j * phase))[:, None] * profile
    z += rng.normal(size=z.shape) + 1j * rng.normal(size=z.shape)
    if gaps:
        z[19:24] = 0
    s = Spectrum(z, 9, 0.00782, 117, 35 / length, 2100, 0.5)
    return s, np.column_stack((s.proton(x), f)), a, g


@pytest.mark.parametrize("method", ["analytical", "refined", "temporal"])
def test_equal_endpoints_distinct_paths(method):
    options = dict(flexible=True)
    if method != "analytical":
        pytest.importorskip("torch")
        options = dict(**MODELS, neural_only=method == "temporal")
    paths = []
    for sign in (-1, 1):
        s, truth, height, _ = single_peak(sign)
        result = estimate(s, **options)
        assert len(result.peaks) == 1
        path = result.coordinates()[0]
        paths.append(path)
        error = np.sqrt(np.mean((path - truth) ** 2, axis=0))
        assert error[0] < 0.002 and error[1] < 0.04
        assert (
            np.sqrt(np.mean((result.heights()[0] - height) ** 2)) < 0.1 * height.mean()
        )
        assert result.heights()[0, 32] < 0.45 * result.heights()[0, [0, -1]].min()
        model = Model(result.spectrum, result.schedule)
        peak = result.peaks[0]
        np.testing.assert_allclose(
            result.prediction[:, peak.window], model.render(peak), atol=1e-10
        )
        np.testing.assert_allclose(result.endpoints()[0], path[[0, -1]].ravel())
        np.testing.assert_allclose(result.at_fraction(0.5)[0], path[31:33].mean(axis=0))
        if method == "temporal":
            np.testing.assert_allclose(result.network_traces()[0, :, :2], path)
    difference = paths[1] - paths[0]
    assert difference[16, 0] < -0.025
    assert difference[48, 0] > 0.025
    assert difference[32, 1] > 0.12


@pytest.mark.parametrize("shape", ["decay", "growth", "recovery"])
def test_heights_can_move_in_both_directions(shape):
    pytest.importorskip("torch")
    s, truth, height, _ = single_peak(-1, 128, shape=shape)
    result = estimate(s, **MODELS)
    assert len(result.peaks) == 1
    assert np.min(result.heights()) >= 0
    assert np.sqrt(np.mean((result.heights()[0] - height) ** 2)) / height.mean() < 0.05
    assert np.sqrt(np.mean((result.coordinates()[0, :, 0] - truth[:, 0]) ** 2)) < 0.002


def test_cycle_keeps_heating_and_cooling_at_same_temperature_separate():
    pytest.importorskip("torch")
    s, truth, _, g = single_peak(cycle=True)
    result = estimate(s, fraction=g, **MODELS)
    path = result.coordinates()[0]
    assert result.hot_index == g.argmax()
    np.testing.assert_allclose(result.endpoints()[0, 2:], path[g.argmax()])
    np.testing.assert_allclose(result.at_fraction(g[16])[0], path[16])
    assert g[16] == pytest.approx(g[-17])
    assert path[16, 0] < path[-17, 0] - 0.02
    np.testing.assert_allclose(path[:, 0], truth[:, 0], atol=0.005)


def test_masked_refits_tables_and_offline_data_agree(tmp_path):
    pytest.importorskip("torch")
    s, truth, height, g = single_peak(gaps=True)
    result = estimate(s, fraction=g, **MODELS)
    checks = validate_signal(s, result, folds=3)
    assert checks.moving_score > 0.8
    assert checks.height_rms.shape == (1, 64)
    assert np.any(checks.height_rms > 0)
    assert result.fit_options["trajectory_weights"] == MODELS["trajectory_weights"]
    path = result.coordinates()[0]
    np.testing.assert_allclose(path[19:24, 0], truth[19:24, 0], atol=0.005)
    np.testing.assert_allclose(result.heights()[0, 19:24], height[19:24], atol=3.0)
    exp = Experiment("demo", tmp_path, "provided", 25, 30)
    refs = {25: {"A": truth[0]}, 27.5: {"A": truth[31:33].mean(axis=0)}}
    tables = summarize(exp, result, refs, checks, drift_ppb=5.95)
    assert tables.comparisons[0]["status"] == "within"
    np.testing.assert_allclose(
        tables.comparisons[0]["predicted_h"], path[31:33, 0].mean()
    )
    write_tables(tmp_path, [tables])
    write_viewer(tmp_path, [panel(result, tables, refs)])
    html = (tmp_path / "index.html").read_text()
    (scan,) = json.loads(
        html.split('type="application/json">')[1].split("</script>")[0]
    )
    with gzip.open(tmp_path / "trajectories.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(g)
    for j, r in enumerate(rows):
        assert (
            (r["measured"] == "True") == scan["measured"][j] == (j not in range(19, 24))
        )
        assert float(r["h_corrected_ppm"]) == pytest.approx(
            path[j, 0] - g[j] * 5 * 0.00595
        )
        assert float(r["fold_rms_height"]) == pytest.approx(
            checks.height_rms[0, j], abs=1e-7
        )
        track = scan["tracks"][0]
        for key, column in (
            ("h", "h_ppm"),
            ("n", "n_ppm"),
            ("height", "height_noise_units"),
        ):
            assert track[key][j] == pytest.approx(float(r[column]), abs=1e-5)
        for k, column in enumerate(
            ("network_h_ppm", "network_n_ppm", "network_height")
        ):
            assert track["network"][k][j] == pytest.approx(float(r[column]), abs=1e-6)


def test_flexible_empty_and_incompatible_options():
    s, _, _, _ = single_peak()
    empty = estimate(s, flexible=True, min_height=1e6)
    assert empty.coordinates().shape == (0, 64, 2)
    assert empty.heights().shape == (0, 64)
    assert empty.endpoints().shape == (0, 4)
    with pytest.raises(ValueError, match="require --weights"):
        estimate(s, trajectory_weights=MODELS["trajectory_weights"])
    with pytest.raises(ValueError, match="refinement"):
        estimate(s, flexible=True, neural_only=True, **MODELS)
