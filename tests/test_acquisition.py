"""Numerical and file-format checks for the finite-FID reference simulator."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks.fidelity import (
    band,
    correlation,
    distribution,
    power_cdf,
    power_distances,
    summarize,
)
from benchmarks.generate import catalog, generate, main, simulate
from nmr_learning.acquisition import COLUMNS, ENSEMBLES, draw, heating, protocol
from nmr_learning.processing import background, distort, transform
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest, read_csv
from nmr_tracks.pairing import read_list
from nmr_tracks.spectrum import Calibration

SCANS = [
    protocol("GB3", "exponential"),
    protocol("PDZ", "cycle", 128),
    protocol("GB3", "linear"),
    protocol("GB1", "exponential"),
]


@pytest.mark.parametrize("p", SCANS)
def test_distinct_clocks_and_shared_nitrogen(p):
    a = draw(p, np.random.default_rng(108))
    np.testing.assert_allclose(np.diff(p.t1), 1 / p.n_sw)
    assert p.t1[0] == p.delay / p.n_sw
    assert np.diff(p.seconds).min() > 4
    assert a.fraction[0] == 0 and a.fraction.max() == 1
    assert p.start_c <= min(a.temperature) <= max(a.temperature) <= p.hot_c
    np.testing.assert_allclose(
        a.fraction,
        (a.temperature - a.temperature[0]) / np.ptp(a.temperature),
        atol=1e-14,
    )
    if p.profile == "linear":
        np.testing.assert_allclose(a.temperature, np.linspace(25, 37.7, p.pairs))
    elif p.profile == "cycle":
        assert 0.4 < a.fraction.argmax() / p.pairs < 0.75
        assert a.fraction[-1] < 0.1
    else:
        slower, _ = heating(replace(p, pair_seconds=1), np.random.default_rng(108))
        assert slower[10] < a.fraction[10]
    group = ENSEMBLES[p.protein]
    side = a.path[group.named : group.named + 2 * group.side_pairs]
    np.testing.assert_array_equal(side[::2, :, 1], side[1::2, :, 1])
    assert np.all(side[1::2, :, 0] > side[::2, :, 0])


def test_constant_intrinsic_and_observed_heights_are_distinct():
    p = protocol("PDZ", "control", 128, start_c=35)
    variable, constant, fixed = [
        draw(p, np.random.default_rng(91), amplitude=setting)
        for setting in ("variable", "constant", "intrinsic")
    ]
    np.testing.assert_array_equal(variable.path, fixed.path)
    np.testing.assert_array_equal(variable.coupling, constant.coupling)
    np.testing.assert_array_equal(variable.phase, fixed.phase)
    assert not variable.fraction.any()
    assert not np.diff(variable.path, axis=1).any()
    assert not np.diff(constant.height, axis=1).any()
    assert np.all(np.diff(fixed.height, axis=1) < 0)
    np.testing.assert_allclose(
        fixed.height / fixed.height[:, :1],
        np.exp(-fixed.rate_n * (p.t1 - p.t1[0])),
    )
    assert not np.allclose(variable.height, fixed.height)


@pytest.mark.parametrize("protein", ["GB3", "PDZ", "GB1"])
def test_seed_preserves_resonances_across_protocols(protein):
    p = protocol(protein, "cycle", 128)
    ramp = draw(p, np.random.default_rng(945))
    for j in (0, 7, ramp.fraction.argmax(), 127):
        fixed = protocol(protein, "control", start_c=ramp.temperature[j])
        control = draw(fixed, np.random.default_rng(945))
        np.testing.assert_allclose(ramp.path[:, j], control.path[:, 0], atol=1e-12)
        np.testing.assert_array_equal(ramp.coupling, control.coupling)
    chord = draw(p, np.random.default_rng(945), trajectory="linear")
    points = [0, ramp.fraction.argmax()]
    np.testing.assert_allclose(ramp.path[:, points], chord.path[:, points], atol=1e-12)


def test_invalid_protocols():
    for settings in [
        dict(protein="GB1", mode="echo"),
        dict(profile="cycle", slow=True),
        dict(profile="control", hot_c=30),
        dict(hot_c=25),
        dict(pairs=16),
        dict(pair_seconds=0),
        dict(start_c=24),
        dict(protein="other"),
    ]:
        with pytest.raises(ValueError):
            protocol(**settings)


@pytest.mark.parametrize("p", SCANS)
def test_direct_transform_against_explicit_quadrature_sum(p):
    """Evaluate every line at selected cells without using an FFT or a lookup."""
    pop = draw(p, np.random.default_rng(981))
    actual = transform(pop)
    m = np.arange(p.direct_points)
    t = m / p.h_sw
    for j in [0, p.pairs // 3, p.pairs - 1]:
        window = np.sin(np.pi * (0.5 + 0.5 * m / (len(m) - 1)))
        window[0] *= p.first_point
        weights = window * np.exp(-pop.rate_h[:, j, None] * t)
        weights *= np.cos(np.pi * pop.coupling[:, None] * t)
        phase = 2 * np.pi * p.t1[j] * p.n_mhz * (pop.path[:, j, 1] - p.n_carrier)
        rotation = pop.height[:, j] * np.exp(1j * (phase + pop.phase))
        for col in (0, 501, round(pop.x[0, j]), COLUMNS - 1):
            angle = 2 * np.pi * (col - pop.x[:, j, None]) * m / COLUMNS
            line = np.cos(angle) + pop.dispersion[:, None] * np.sin(angle)
            center = (line * weights).sum(1) / weights.sum(1)
            np.testing.assert_allclose(actual[j, col], rotation @ center, atol=1e-9)
    restored = Calibration(0.79, 0.13).apply(distort(actual, 0.79, 0.13))
    np.testing.assert_allclose(restored, actual, atol=1e-10)


@pytest.mark.parametrize("p", SCANS)
def test_processed_background(p):
    z = background(p, np.random.default_rng(38))
    axis = p.h_left - p.h_step * np.arange(COLUMNS)
    blank = z[:, (-2.5 < axis) & (axis < -1.5)]
    assert 0.49 < correlation(blank[:, 1:], blank[:, :-1]) < 0.67
    assert abs(correlation(blank[1:], blank[:-1])) < 0.1
    if p.baseline_points:
        np.testing.assert_allclose(z[:, -206:].mean(1), 0, atol=1e-12)
    if p.protein == "GB1":
        assert correlation(blank[:, 8:], blank[:, :-8]) > 0.10
        assert np.mean(abs(z[:, COLUMNS // 2])) < np.mean(abs(blank))


@pytest.mark.parametrize("p", SCANS)
def test_early_solvent_signal_has_opposite_wings_and_preserves_receiver_draw(p):
    with_signal = background(p, np.random.default_rng(3492))
    without = background(p, np.random.default_rng(3492), transient=False)
    change = with_signal - without
    axis = p.h_left - p.h_step * np.arange(COLUMNS)
    left = abs(axis - 4.25) < 0.1
    right = abs(axis - 5.3) < 0.1
    assert change[0, left].real.mean() > 0
    assert change[0, right].real.mean() < 0
    assert np.all(change.imag == 0)
    factor = 0.47 if p.mode == "echo" else 0.3
    np.testing.assert_allclose(change[1], factor * change[0], atol=1e-12)
    np.testing.assert_array_equal(with_signal[2:], without[2:])
    if p.baseline_points:
        np.testing.assert_allclose(change[:, -206:].mean(1), 0, atol=1e-12)


@pytest.mark.parametrize("p", SCANS)
def test_export_and_reopen(tmp_path, p):
    example = generate(tmp_path, p, 50, missing=True)
    s = read_ft1(tmp_path, "auto", h_range=(-8, 18))
    assert s.mode == p.mode
    assert s.pipe_header[95] == p.direct_points
    assert s.pipe_header[418] == p.first_point - 1
    assert s.signal.shape == (p.pairs, COLUMNS)
    assert band(s, -2.5, -1.5).shape[1] > 100
    np.testing.assert_allclose(s.signal, example.spectrum.signal, atol=3e-5, rtol=2e-7)
    np.testing.assert_allclose(s.t1, p.t1, rtol=1e-7)
    assert s.h_left == pytest.approx(p.h_left, abs=1e-6)
    assert s.n_carrier == pytest.approx(p.n_carrier, abs=5e-6)
    if p.baseline_points:
        np.testing.assert_allclose(s.signal[:, -206:].mean(1), 0, atol=1e-7)
    plane = np.fromfile(tmp_path / "test.ft2", dtype="<f4")
    assert tuple(plane[[219, 99]]) == (1024, COLUMNS)
    np.testing.assert_allclose(
        plane[512:].reshape(-1, COLUMNS), example.spectrum.conventional(), rtol=1e-7
    )
    meta = json.loads((tmp_path / "simulation.json").read_text())
    pop = example.truth
    assert meta["hot_increment"] == example.hot_index
    np.testing.assert_array_equal(
        np.loadtxt(tmp_path / "temperatures.txt"), pop.temperature
    )
    assert meta["achieved_start_c"] == pop.temperature[0]
    assert meta["achieved_hot_c"] == pop.temperature.max()
    for filename, j in [("start.list", 0), ("hot.list", example.hot_index)]:
        labels = read_list(tmp_path / filename)
        assert len(labels) == pop.named.sum() < len(pop.path)
        np.testing.assert_allclose(
            list(labels.values()), pop.path[pop.named, j], atol=1e-8
        )
    rows = read_csv(tmp_path / "truth.csv")
    assert len(rows) == p.pairs * len(pop.path)
    used = np.any(s.signal, 1)
    assert 0 < sum(~used) < p.pairs // 4
    assert [int(r["observed"]) for r in rows[: p.pairs]] == used.tolist()
    assert np.all(np.any(example.clean[~used], 1))


def test_paired_rendering_and_output_guard(tmp_path):
    p = protocol("GB3", "linear")
    a = generate(tmp_path, p, 145)
    b = simulate(p, 145, trajectory="linear", amplitude="constant", missing=True)
    np.testing.assert_array_equal(a.truth.path[:, [0, -1]], b.truth.path[:, [0, -1]])
    assert not np.array_equal(a.truth.path, b.truth.path)
    use = np.any(b.spectrum.signal, 1)

    def residual(example):
        return (
            example.spectrum.signal[use] - example.clean[use]
        ) * example.spectrum.noise

    np.testing.assert_allclose(residual(a), residual(b), atol=1e-11)
    with pytest.raises(ValueError, match="not empty"):
        generate(tmp_path, p, 146)


def test_experimental_protocol_coverage():
    protocols = [p for _, p in catalog()]
    assert len(protocols) == 40
    assert sum(p.baseline_points > 0 for p in protocols) == 5
    assert {p.direct_points for p in protocols} == {946, 955, 1024}


def test_catalog_cli(tmp_path):
    dest = tmp_path / "input"
    args = ["--like", "PDZ/linear_25_to_37.7_N128_fast", "--out", str(dest)]
    with pytest.raises(SystemExit):
        main([*args, "--pairs", "64"])
    assert not dest.exists()
    main([*args, "--pair-seconds", "4.1"])
    meta = json.loads((dest / "simulation.json").read_text())
    settings = meta["protocol"]
    assert settings["mode"] == "echo" and settings["protein"] == "PDZ"
    assert settings["pair_seconds"] == 4.1
    assert read_ft1(dest, "echo").signal.shape[0] == settings["pairs"] == 128


def test_signed_plane_power_distance_has_correct_units():
    h = np.array([9.1, 9.0])
    n = np.array([119.0, 117.0])
    first = power_cdf(h, n, np.array([[1.0, 0.0], [0.0, 0.0]]))
    second = power_cdf(h, n, np.array([[0.0, 0.0], [0.0, -2.0]]))
    delta = power_distances(first, second)
    assert delta["power_h_hz"] == 60
    assert delta["power_n_hz"] == 120
    assert 60 < delta["power_sliced_hz"] < 120
    assert not any(power_distances(first, first).values())


def test_distribution_score_and_interval_against_pairwise_formula():
    actual = np.array([0, 3.0, 1.0])
    samples = np.array([[0, -2, 1, 0], [1, 1, 2, 1], [1, 1, 1, 1]])
    mae = abs(samples - actual[:, None]).mean()
    spread = abs(samples[:, :, None] - samples[:, None]).mean()
    score, covered = distribution(actual, samples)
    assert score == pytest.approx(mae - spread / 2)
    assert covered == 2
    score, covered = distribution(actual, actual[:, None])
    assert score == 0 and covered == 3


def test_audit_summary_pairs_draws_with_the_correct_measured_acquisition():
    rows = []
    for name, value in [("one", 0), ("two", 10)]:
        for source, diff in [
            ("measured", 0),
            ("legacy", 3),
            ("calibrated", -2),
            ("anchored", 1),
        ]:
            rows.append(
                dict(
                    experiment=name,
                    split="check",
                    source=source,
                    seed="",
                    rms=value + diff,
                )
            )
    (result,) = summarize(rows, intervals=True)
    assert result["calibrated_mae"] == result["calibrated_crps"] == 2
    assert result["improved_scans"] == result["anchored_improved_scans"] == 2
    assert result["anchored_covered"] == 0


def test_start_list_conditions_only_named_coordinates_and_preserves_motion(tmp_path):
    p = protocol("GB1", "exponential", start_c=40)
    ref = tmp_path / "cold.list"
    ref.write_text(
        "Assignment w1 w2\n1 A1N-H 121.26 8.86\n2 G2N-H 110.9 7.12\n"
        "?-? 117 8.1\nK3N-H 171 8.0\n"
    )
    dest = tmp_path / "anchored"
    anchored = generate(dest, p, 915, reference_list=ref)
    base = simulate(p, 915)
    cold = draw(protocol("GB1", "control", start_c=40), np.random.default_rng(915))
    assert anchored.reference == dict(
        sha256=digest(ref),
        temperature_c=40,
        used_height_ranks=False,
        outside_window=["K3N-H"],
    )
    assert anchored.truth.temperature[0] > p.start_c
    labels = read_list(ref)
    assert set(anchored.labels.values()) == {"A1N-H", "G2N-H"}
    assert anchored.truth.named.sum() == 2
    for i, label in anchored.labels.items():
        # A supplied stable reference predates the first acquired pair.
        motion = base.truth.path[i] - cold.path[i, 0]
        np.testing.assert_allclose(anchored.truth.path[i], labels[label] + motion)
    mask = ~anchored.truth.named
    np.testing.assert_array_equal(anchored.truth.path[mask], base.truth.path[mask])
    np.testing.assert_allclose(
        anchored.truth.height * anchored.spectrum.noise,
        base.truth.height * base.spectrum.noise,
    )
    for filename, j in [("start.list", 0), ("hot.list", anchored.hot_index)]:
        points = read_list(dest / filename)
        assert len(points) == 2
        for i, label in anchored.labels.items():
            np.testing.assert_allclose(
                points[label], anchored.truth.path[i, j], atol=1e-8
            )
    truth = read_csv(dest / "truth.csv")
    assert all(
        r["assignment"] == anchored.labels.get(int(r["peak"]) - 1, "") for r in truth
    )


def test_reference_height_matching_is_invariant_to_gain_and_input_order(tmp_path):
    ref = tmp_path / "pdz.list"
    header = "Assignment w1 w2 Data Height S/N\n"
    ref.write_text(header + "A1N-H 120 8.3 30 3\nV2N-H 122 8.4 80 8\n")
    p = protocol("PDZ", "cycle")
    first = simulate(p, 38, reference_list=ref)
    assert first.reference["used_height_ranks"]
    ref.write_text(header + "V2N-H 122 8.4 800 8\nA1N-H 120 8.3 300 3\n")
    second = simulate(p, 38, reference_list=ref)
    assert first.labels == second.labels
    np.testing.assert_array_equal(first.spectrum.signal, second.spectrum.signal)
    labels = read_list(ref)
    for i, label in first.labels.items():
        np.testing.assert_allclose(first.truth.path[i, 0], labels[label])
    ref.write_text("Assignment w1 w2\nV2N-H 122 8.4 800\nA1N-H 120 8.3 300\n")
    unranked = simulate(p, 38, reference_list=ref)
    assert not unranked.reference["used_height_ranks"]
    ref.write_text(header + "V2N-H 122 8.4 300 3\nA1N-H 120 8.3 300 3\n")
    tied = simulate(p, 38, reference_list=ref)
    assert not tied.reference["used_height_ranks"]
    np.testing.assert_array_equal(tied.spectrum.signal, unranked.spectrum.signal)


def test_reference_requires_a_usable_list(tmp_path):
    ref = tmp_path / "ref.list"
    for text in [
        "?-? 121 8\n",
        "A1N-H 169.3 8\n",
        "".join(f"A{i}N-H 116 8\n" for i in range(55)),
    ]:
        ref.write_text(text)
        with pytest.raises(ValueError, match="assigned in-band"):
            simulate(protocol("GB3"), 43, reference_list=ref)


def test_stable_spectrum_adds_unlisted_lines_without_revealing_their_names(tmp_path):
    source = tmp_path / "stable"
    generate(source, protocol("GB3", "control"), 334)
    ref = source / "start.list"
    ft1 = source / "test.ft1"
    p = protocol("GB3", "cycle", 128)
    dest = tmp_path / "example"
    result = generate(dest, p, 93, reference_list=ref, reference_ft1=source)
    info = json.loads((dest / "simulation.json").read_text())["reference"]
    assert info["ft1_sha256"] == digest(ft1)
    assert info["ft1_pairs"] == 64 and info["ft1_mode"] == "states"
    assert info["used_height_ranks"]
    assert 0 < info["unlisted_matched"] <= info["unlisted_maxima"]
    assert read_list(dest / "start.list") == read_list(ref)

    original = simulate(p, 93)
    new, old = result.truth, original.truth
    # Real data contribute only static positions and relative strengths.
    moved = np.any(new.path[:, 0] != old.path[:, 0], axis=1)
    assert moved.sum() == new.named.sum() + info["unlisted_matched"]
    np.testing.assert_allclose(
        np.diff(new.path, axis=1), np.diff(old.path, axis=1), atol=1e-12
    )
    a = new.height * result.spectrum.noise
    b = old.height * original.spectrum.noise
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b))
    assert not np.allclose(a, b)
    np.testing.assert_allclose(a / a[:, :1], b / b[:, :1])
    np.testing.assert_array_equal(new.temperature, old.temperature)
    np.testing.assert_allclose(
        (result.spectrum.signal - result.clean) * result.spectrum.noise,
        (original.spectrum.signal - original.clean) * original.spectrum.noise,
        atol=1e-11,
    )

    # Changing the receiver gain in the control cannot change the simulation.
    data = np.fromfile(ft1, dtype="<f4")
    data[512:] *= 2
    scaled = tmp_path / "scaled.ft1"
    data.tofile(scaled)
    rerun = simulate(p, 93, reference_list=ref, reference_ft1=scaled)
    np.testing.assert_array_equal(rerun.spectrum.signal, result.spectrum.signal)


def test_stable_spectrum_requires_listed_signal(tmp_path):
    folder = tmp_path / "control"
    p = protocol("PDZ", "cycle")
    with pytest.raises(ValueError, match="requires a --reference-list"):
        simulate(p, 348, reference_ft1=folder)
    generate(folder, protocol("PDZ", "control", 128), 904)
    blank = tmp_path / "blank.list"
    blank.write_text("Assignment w1 w2\nQ1N-H 101.2 11.32\n")
    with pytest.raises(ValueError, match="Too little signal"):
        simulate(p, 348, reference_list=blank, reference_ft1=folder)


def test_protocols_match_local_acquisition_headers():
    items = list(catalog())
    if not all((Path(e.path) / "test.ft1").is_file() for e, _ in items):
        pytest.skip("Optional experimental collection unavailable")
    for exp, p in items:
        s = read_ft1(exp.path, p.mode, (-8, 18), carriers=exp.carriers)
        assert s.signal.shape == (p.pairs, COLUMNS)
        assert s.pipe_header[95] == p.direct_points
        assert s.pipe_header[418] == p.first_point - 1
        assert s.h_left == pytest.approx(p.h_left, abs=1e-6)
        assert s.h_step == pytest.approx(p.h_step, rel=1e-7)
        assert s.n_carrier == pytest.approx(p.n_carrier, abs=5e-6)
        np.testing.assert_allclose(s.t1, p.t1, rtol=1e-7)
        if p.baseline_points:
            # CBF precedes storage in single precision. The residual is
            # below 3e-6 noise units in these scans, versus ~0.006 at 205.
            np.testing.assert_allclose(
                s.signal[:, -p.baseline_points :].mean(1), 0, atol=1e-5
            )
