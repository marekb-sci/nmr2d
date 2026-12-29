"""Calibration changes remain local, replayable and independent of code versions."""

import json
import subprocess
from dataclasses import FrozenInstanceError, replace
from zipfile import ZipFile

import numpy as np
import pytest

import train
from benchmarks.generate import catalog, main, simulate
from nmr_learning.acquisition import draw, protocol
from nmr_learning.calibration import (
    DEFAULT_FILE,
    default_calibration,
    load_calibration,
    parse_calibration,
)
from nmr_learning.colab import SNAPSHOT
from nmr_learning.processing import background, instrument
from nmr_tracks.artifacts import digest


def edited(*changes):
    source = DEFAULT_FILE.read_text()
    for old, new in changes:
        assert old in source
        source = source.replace(old, new, 1)
    return source.encode()


@pytest.mark.parametrize(
    "old,new",
    [
        ("schema = 1", "schema = 2"),
        ('id = "hsqc-v1"', 'id = "bad/id"'),
        ("lag_sd_s = 2.0", ""),
        ("lag_sd_s = 2.0", "lag_sd_s = 2.0\nunknown = 3"),
        ("lag_sd_s = 2.0", "lag_sd_s = -1"),
        ("h_mhz = 600.633", "h_mhz = nan"),
        ("pair_seconds = 4.65", "pair_seconds = 0"),
        ("direct_points = 955", "direct_points = 1040"),
        ("baseline_points = 206", "baseline_points = 2048"),
        ("delay = 0.5", "delay = 0"),
        ("named = 54", "named = true"),
        ("named = 54", "named = 2"),
        ("side_pairs = 5", "side_pairs = -1"),
        ("strong_extra = 5", "strong_extra = 50"),
        ('instrument = "bruker"', 'instrument = "varian"'),
        ("slope_rho = 0.31", "slope_rho = -1.2"),
        ("[0.61, 4.5]", "[0.61]"),
        ("[2.5, 10.1]", "[2.5, -12]"),
        ("knots_c = [25, 30,", "knots_c = [25, 25,"),
        ("0.0231, 0.0236", "0.0231"),
        ("[5.0, 140.0]", "[5.0, 160.0]"),
        ("dip_probability = 0.025", "dip_probability = 1"),
        ("gap_probability = 0.10", "gap_probability = 1.1"),
        ("block_fraction = 0.0625", "block_fraction = 0.95"),
        ("weights_128 = [1.0, 1.0]", "weights_128 = [0, 0]"),
        ("[25, 30], [30, 35]", "[30, 25], [30, 35]"),
    ],
)
def test_invalid_snapshot(old, new):
    with pytest.raises(ValueError):
        parse_calibration(edited((old, new)))


def test_invalid_config_fails_before_output_and_allocation(tmp_path, monkeypatch):
    cfg = tmp_path / "bad.toml"
    cfg.write_text("schema = 1\n")
    flags = ["--calibration", str(cfg), "--out", str(tmp_path / "run")]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Colab launch"))
    for entry in (main, train.main):
        with pytest.raises(SystemExit):
            entry(flags)
        assert not (tmp_path / "run").exists()


def test_read_only_default_and_no_stale_user_file(tmp_path):
    cfg = tmp_path / "custom.toml"
    original = default_calibration()
    assert original is load_calibration()
    with pytest.raises(FrozenInstanceError):
        original.protein.PDZ.echo_side_gain = 2.35
    cfg.write_bytes(original.source)
    first = load_calibration(cfg)
    cfg.write_bytes(edited(("echo_side_gain = 1.60", "echo_side_gain = 2.35")))
    second = load_calibration(cfg)
    assert first.sha256 == original.sha256 != second.sha256
    assert second.sha256 == digest(cfg)
    assert second.protein.PDZ.echo_side_gain == 2.35
    assert default_calibration().protein.PDZ.echo_side_gain == 1.60


def test_pdz_gain_isolated_across_catalog():
    other = parse_calibration(
        edited(("echo_side_gain = 1.60", "echo_side_gain = 2.35"))
    )
    changed = []
    for exp, p in catalog():
        q = replace(p, calibration=other)
        a, b = np.random.default_rng(42), np.random.default_rng(42)
        old = draw(p, a, bright_loss=False)
        new = draw(q, b, bright_loss=False)
        np.testing.assert_array_equal(new.path, old.path)
        np.testing.assert_array_equal(new.rate_n, old.rate_n)
        assert a.bit_generator.state == b.bit_generator.state
        if p.protein == "PDZ" and p.mode == "echo":
            changed.append(exp.name)
            first = p.group.named
            last = first + 2 * p.group.side_pairs
            expected = old.height.copy()
            expected[first:last] *= 2.35 / 1.60
            np.testing.assert_allclose(new.height, expected, rtol=1e-14)
            assert instrument(p, a) == instrument(q, b)
            np.testing.assert_array_equal(background(p, a), background(q, b))
        else:
            np.testing.assert_array_equal(new.height, old.height)
    assert len(changed) == 5


def test_explicit_protocol_overrides_and_round_trip(tmp_path):
    cfg = tmp_path / "alternate.toml"
    cfg.write_bytes(
        edited(
            ('id = "hsqc-v1"', 'id = "pdz-echo"'),
            ("pair_seconds = 4.65", "pair_seconds = 4.21"),
            ("echo_side_gain = 1.60", "echo_side_gain = 1.04"),
        )
    )
    dest = tmp_path / "preset"
    options = ["--like", "PDZ/linear_25_to_37.7_N128_fast", "--calibration", str(cfg)]
    main([*options, "--out", str(dest)])
    meta = json.loads((dest / "simulation.json").read_text())
    assert meta["calibration"] == dict(id="pdz-echo", schema=1, sha256=digest(cfg))
    assert meta["resolved_pair_seconds"] == 4.21
    assert meta["algorithm_revision"] and len(meta["algorithm_sha256"]) == 64
    snapshot = dest / "calibration.toml"
    assert snapshot.read_bytes() == cfg.read_bytes()
    again = tmp_path / "replay"
    main(
        [
            "--out",
            str(again),
            "--calibration",
            str(snapshot),
            "--protein",
            "PDZ",
            "--profile",
            "linear",
            "--pairs",
            "128",
        ]
    )
    for name in ("test.ft1", "test.ft2", "truth.csv", "start.list", "hot.list"):
        assert digest(dest / name) == digest(again / name)
    main([*options, "--pair-seconds", "6.2", "--out", str(tmp_path / "override")])
    meta = json.loads((tmp_path / "override/simulation.json").read_text())
    assert meta["resolved_pair_seconds"] == 6.2


def test_nominal_reference_replay_uses_selected_snapshot(tmp_path):
    cfg = parse_calibration(
        edited(("center = [8.39, 121.3]", "center = [8.57, 121.7]"))
    )
    p = protocol("GB3", "control", calibration=cfg)
    ref = tmp_path / "stable.list"
    cold = draw(p, np.random.default_rng(250))
    h, n = cold.path[20, 0]
    ref.write_text(f"Assignment w1 w2\nREF {n} {h}\n")
    plain = simulate(p, 250)
    anchored = simulate(p, 250, reference_list=ref)
    assert anchored.labels == {20: "REF"}
    np.testing.assert_array_equal(plain.spectrum.signal, anchored.spectrum.signal)


@pytest.mark.parametrize("network", ["detector", "temporal"])
def test_worker_uses_only_selected_calibration(tmp_path, network):
    pytest.importorskip("torch")
    from nmr_learning.sequence_data import SeriesSimulator
    from nmr_learning.stream import random_protocol
    from nmr_learning.synthetic import Simulator
    from nmr_learning.train import scenario_settings

    cfg = tmp_path / "selected.toml"
    cfg.write_bytes(
        edited(
            ("control_probability = 0.20", "control_probability = 1.0"),
            ("gap_probability = 0.10", "gap_probability = 1.0"),
            ("weights_64 = [1.0, 1.0, 1.0]", "weights_64 = [0, 0, 1]"),
        )
    )
    output = tmp_path / network
    train.main(
        [
            "--network",
            network,
            "--calibration",
            str(cfg),
            "--out",
            str(output),
            "--prepare-only",
        ]
    )
    with ZipFile(output / "source.zip") as source:
        assert source.read(SNAPSHOT) == cfg.read_bytes()
        assert [p for p in source.namelist() if not p.endswith(".py")] == [SNAPSHOT]
        snapshot = parse_calibration(source.read(SNAPSHOT))
    assert snapshot.sha256 == digest(output / "calibration.toml")
    options, report = scenario_settings(
        network, "curved", "variable", "calibrated", snapshot
    )
    assert report["calibration"]["sha256"] == digest(cfg)
    assert report["training_policy"]["gap_probability"] == 1
    cls = Simulator if network == "detector" else SeriesSimulator
    stream = cls("cpu", 321, **options)
    p = random_protocol(stream.rng, 64, stream.calibration)
    assert (p.protein, p.profile) == ("GB1", "control")
    batch = stream.sample(16, 64)
    assert batch.profile.eq(3).all()
    mask = batch.scan.observed if network == "detector" else batch.observed
    assert (~mask).any(dim=1).all()


def test_legacy_package_has_no_snapshot(tmp_path):
    train.main(["--simulation", "legacy", "--prepare-only", "--out", str(tmp_path)])
    with ZipFile(tmp_path / "source.zip") as source:
        assert all(p.endswith(".py") for p in source.namelist())
    assert "--calibration" not in (tmp_path / "run.py").read_text()
