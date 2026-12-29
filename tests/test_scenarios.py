"""Crossed synthetic distributions and Colab worker configuration, without training."""

import json
from itertools import product
from zipfile import ZipFile

import numpy as np
import pytest
from test_trajectories import single_peak

import train
from nmr_learning.colab import SNAPSHOT
from nmr_tracks import estimate

SCENARIOS = list(product(("linear", "curved"), ("constant", "variable")))


@pytest.mark.parametrize("trajectory,amplitude", SCENARIOS)
@pytest.mark.parametrize("network", ["detector", "temporal"])
def test_worker_distribution(tmp_path, network, trajectory, amplitude):
    train.main(
        [
            "--network",
            network,
            "--trajectory",
            trajectory,
            "--amplitude",
            amplitude,
            "--prepare-only",
            "--out",
            str(tmp_path),
        ]
    )
    launch = (tmp_path / "run.py").read_text()
    assert f"'--trajectory', '{trajectory}'" in launch
    assert f"'--amplitude', '{amplitude}'" in launch
    expected = "train_sequence" if network == "temporal" else "train"
    assert f'"nmr_learning.{expected}"' in launch
    with ZipFile(tmp_path / "source.zip") as source:
        assert source.read(SNAPSHOT) == (tmp_path / "calibration.toml").read_bytes()
        for path in source.namelist():
            if path == SNAPSHOT:
                continue
            assert path.startswith("nmr_learning/") and path.endswith(".py")
            compile(source.read(path), path, "exec")


@pytest.mark.parametrize("trajectory,amplitude", SCENARIOS)
@pytest.mark.parametrize("simulation", ["calibrated", "legacy"])
def test_physical_paths_and_height_targets(trajectory, amplitude, simulation):
    torch = pytest.importorskip("torch")
    from nmr_learning.sequence_data import SeriesSimulator
    from nmr_learning.synthetic import Simulator

    scenario = dict(trajectory=trajectory, amplitude=amplitude, simulation=simulation)
    n = 64
    detector = Simulator("cpu", 347, **scenario).sample(48, n)
    series = SeriesSimulator("cpu", 347, **scenario).sample(48, n)
    valid = detector.labels[..., 4] > 0
    rows = torch.where(valid)[0]
    for data, paths, index in [
        (detector, detector.path[valid], rows),
        (series, series.path, torch.arange(len(series.path))),
    ]:
        g = data.true_fraction[index]
        hot = paths[torch.arange(len(g)), g.argmax(1)]
        chord = paths[:, :1] + g[:, :, None] * (hot[:, None] - paths[:, :1])
        error = (paths - chord).abs().amax(dim=(1, 2))
        if trajectory == "linear":
            assert error.max() < 1e-5
        else:
            assert torch.all(error[data.profile[index] != 3] > 1e-5)
        assert torch.all(error[data.profile[index] == 3] < 1e-5)
    for height in (detector.envelope[valid], series.targets[:, 2]):
        difference = (height - height[..., :1]).abs().amax(-1)
        if amplitude == "constant":
            assert torch.all(difference == 0)
        else:
            assert torch.all(difference > 0)


@pytest.mark.parametrize("trajectory,amplitude", SCENARIOS)
@pytest.mark.parametrize("simulation", ["calibrated", "legacy"])
def test_synthetic_validation_and_test_scenarios(trajectory, amplitude, simulation):
    pytest.importorskip("torch")
    from nmr_learning.network import Detector
    from nmr_learning.sequence import TrajectoryNet
    from nmr_learning.train import evaluate
    from nmr_learning.train_sequence import breakdown
    from nmr_learning.train_sequence import evaluate as evaluate_series

    options = dict(trajectory=trajectory, amplitude=amplitude, simulation=simulation)
    examples = evaluate(Detector(), 347, 2, 4, "cpu", **options)
    assert len(examples) == 8
    test = evaluate_series(TrajectoryNet(), "cpu", 347, 2, 24, **options)
    assert np.isfinite(test).all()
    report = breakdown(test)
    json.dumps(report, allow_nan=False)
    assert sum(row["tracks"] for row in report["test_by_height"].values()) == 48
    if amplitude == "constant":
        assert set(report["test_by_height"]) == {"flat"}
    elif simulation == "legacy":
        assert len(report["test_by_height"]) > 1
    else:
        assert report["test_by_height"]["decay"]["tracks"] > 24


@pytest.mark.parametrize("trajectory,amplitude", SCENARIOS)
def test_constraints_act_during_signal_fitting(trajectory, amplitude):
    scan, _, _, g = single_peak(-1)
    result = estimate(
        scan,
        fraction=g,
        flexible=trajectory == "curved",
        constant_amplitude=amplitude == "constant",
    )
    assert result.peaks
    positions = result.coordinates()
    chord = positions[:, :1] + g[:, None] * (positions[:, -1:] - positions[:, :1])
    residual = np.max(abs(positions - chord))
    assert (residual < 1e-12) == (trajectory == "linear")
    spread = np.ptp(result.heights(), axis=1)
    assert (spread.max() == 0) == (amplitude == "constant")


def test_unknown_synthetic_conditions_are_rejected():
    pytest.importorskip("torch")
    from nmr_learning.synthetic import Simulator

    with pytest.raises(ValueError, match="trajectory"):
        Simulator("cpu", 1, trajectory="other")
    with pytest.raises(ValueError, match="amplitude"):
        Simulator("cpu", 1, amplitude="other")
