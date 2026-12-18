"""Verify that the acquisition can determine more than the endpoints."""

import json
from pathlib import Path

import numpy as np
import pytest
from local_data import networks
from scipy.special import voigt_profile

from nmr_tracks import Spectrum, estimate
from nmr_tracks.artifacts import read_csv, read_scan
from nmr_tracks.fit import Model
from nmr_tracks.pairing import pair
from nmr_tracks.prediction import scan_from_result
from nmr_tracks.scoring import evaluate
from nmr_tracks.validation import validate_signal
from nmr_viewer.saved import main as view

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
    s = Spectrum(z, 9, 0.00782, 117, 35 / length, 2100, 0.5, h_obs=600, n_obs=60)
    return s, np.column_stack((s.proton(x), f)), a, g


@pytest.mark.parametrize("method", ["analytical", "refined", "temporal"])
def test_equal_endpoints_distinct_paths(method):
    options = dict(flexible=True)
    if method != "analytical":
        pytest.importorskip("torch")
        if not all(path.exists() for path in MODELS.values()):
            pytest.skip("Optional neural checkpoints absent in learning/")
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
@networks
def test_heights_can_move_in_both_directions(shape):
    pytest.importorskip("torch")
    s, truth, height, _ = single_peak(-1, 128, shape=shape)
    result = estimate(s, **MODELS)
    assert len(result.peaks) == 1
    assert np.min(result.heights()) >= 0
    assert np.sqrt(np.mean((result.heights()[0] - height) ** 2)) / height.mean() < 0.05
    assert np.sqrt(np.mean((result.coordinates()[0, :, 0] - truth[:, 0]) ** 2)) < 0.002


@networks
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


@networks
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
    source = tmp_path / "source.ft1"
    s.signal.tofile(source)
    raw = scan_from_result(result, source)
    start, middle = tmp_path / "start.list", tmp_path / "middle.list"
    for file, (h, n) in [(start, truth[0]), (middle, truth[31:33].mean(axis=0))]:
        file.write_text(f"A {n} {h}\n")
    paired = tmp_path / "paired"
    pair(raw, start).save(paired)
    fitted = read_scan(paired, "paired")
    summary, (comparison,) = evaluate(fitted, middle, fraction=0.5)
    assert summary["within"] == 1
    assert comparison["status"] == "within"
    np.testing.assert_allclose(comparison["predicted_h"], path[31:33, 0].mean())
    viewer = tmp_path / "viewer"
    view([str(paired), "--out", str(viewer)])
    html = (viewer / "index.html").read_text()
    (scan,) = json.loads(
        html.split('type="application/json">')[1].split("</script>")[0]
    )
    rows = read_csv(paired / "trajectories.csv")
    assert len(rows) == len(g)
    network = result.network_traces()
    assert network.shape == (1, len(g), 3) and np.isfinite(network).all()
    assert np.isfinite(checks.height_rms).all()
    for j, r in enumerate(rows):
        assert (
            (r["measured"] == "True") == scan["measured"][j] == (j not in range(19, 24))
        )
        track = scan["tracks"][0]
        assert r["assignment"] == track["assignment"] == "A"
        for key, column, expected in (
            ("h", "h_ppm", path[j, 0]),
            ("n", "n_ppm", path[j, 1]),
            ("height", "height_noise_units", result.heights()[0, j]),
        ):
            assert track[key][j] == float(r[column]) == expected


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
