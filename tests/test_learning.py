"""Neural projection, simulator, objective and endpoint tests. No optimizer steps."""

import numpy as np
import pytest

from nmr_tracks import Spectrum, estimate
from nmr_tracks.artifacts import read_scan
from nmr_tracks.detection import Seed
from nmr_tracks.prediction import scan_from_result
from nmr_tracks.validation import validate_signal

torch = pytest.importorskip("torch")

from nmr_learning import network as net  # noqa: E402
from nmr_learning.features import Acquisition, project, shift_traces  # noqa: E402
from nmr_learning.synthetic import MARGIN, ROWS, WIDTH, Simulator, schedule  # noqa: E402
from nmr_learning.train import evaluate, inputs, learning_rate  # noqa: E402


def simple_scan(n=64, delay=0.5):
    return Acquisition(
        torch.linspace(0, 1, n)[None],
        torch.tensor([0.0]),
        torch.tensor([delay], dtype=torch.float),
        torch.tensor([35 / n]),
        torch.ones((1, n), dtype=torch.bool),
    )


@pytest.mark.parametrize("delay", [0.0, 0.5])
def test_projection_has_correct_phase_and_frequency(delay):
    scan = simple_scan(delay=delay)
    scan.observed[0, ::5] = False
    # A pure positive frequency of 3.5 native bins. The matched projection
    # has real amplitude 12 after undoing feature compression.
    z = torch.zeros(1, 64, 18, dtype=torch.complex64)
    z[0, :, 7] = 12 * torch.exp(3.5j * scan.phase[0])
    z[~scan.observed] = 1e4j
    features = project(z, scan)
    assert features.shape == (1, 80, 128, 18)
    profile = torch.sinh(3 * features[0, 3, :, 7])
    assert profile.argmax() == 71
    assert profile[71].item() == pytest.approx(12, abs=1e-5)
    assert features[0, 38, 71, 7].abs() < 1e-5
    # Cropping for training preserves the calibrated coordinates.
    cropped = project(z, scan, rows=32, margin=2)
    torch.testing.assert_close(cropped, features[:, :, 48:80, 2:-2])


def test_shift_interpolation_cannot_wrap_edges():
    signal = torch.tensor([[[1j, 2j, 3j, 4j]]])
    identity = shift_traces(signal, torch.zeros(1, 1, 1), margin=0)
    torch.testing.assert_close(identity, signal)
    trial = torch.tensor([[[1.25, -1.25]]])
    shifted = shift_traces(signal, trial, margin=0)
    assert shifted[0, 0, 0] == 2.25j
    assert shifted[0, 0, 2] == 0
    assert shifted[0, 0, 4] == 0
    assert shifted[0, 0, 7] == 2.75j


def test_half_pixel_center_is_counted_once():
    labels = torch.tensor([[[4.5, 0.25, 4.5, 0.25, 7.0]]])
    center, _, _ = net.targets(labels, simple_scan(), ROWS, WIDTH)
    assert center.sum() == 1


def test_all_schedule_shapes():
    t = torch.linspace(0, 1, 128)
    params = torch.tensor([[0.15, 1.5, 0.04, 0.13, 0.5]]).expand(4, -1)
    g = schedule(t, torch.arange(4), params)
    torch.testing.assert_close(g[[0, 3]], t.expand(2, -1))
    assert g[1, 0] == 0 and g[1, -1] == 1 and g[1, 25] > 0.5
    assert g[2].max() == 1 and g[2, -1] < 0.01
    assert torch.all(g.diff()[1] >= 0)


@pytest.mark.parametrize("n", [64, 128])
@pytest.mark.parametrize("simulation", ["legacy", "calibrated"])
def test_synthetic_stream_and_loss(n, simulation):
    simulator = Simulator("cpu", 77, simulation=simulation)
    first = simulator.sample(12, n)
    repeated = Simulator("cpu", 77, simulation=simulation).sample(12, n)
    another = Simulator("cpu", 78, simulation=simulation).sample(12, n)
    torch.testing.assert_close(first.signal, repeated.signal)
    assert not torch.equal(first.signal, simulator.sample(12, n).signal)
    assert not torch.equal(first.signal, another.signal)
    assert first.signal.shape == (12, n, WIDTH + 2 * MARGIN)
    assert not first.signal[~first.scan.observed].any()
    assert first.true_fraction.min() == 0 and first.true_fraction.max() == 1
    if simulation == "legacy":
        assert torch.all(first.labels[:, -2:, 4] == 0)
    else:
        x0, f0, x1, f1, height = first.labels.unbind(-1)
        gh, gn = first.scan.pivots()
        x = (x0 + (x1 - x0) * gh[:, None]).round()
        y = (2 * (f0 + (f1 - f0) * gn[:, None]) + ROWS // 2).round()
        assert torch.all(((x >= 0) & (x < WIDTH) & (y >= 0) & (y < ROWS))[height > 0])
    assert (first.labels[..., 4] > 0).any()
    features = inputs(first)
    truth = net.targets(first.labels, first.scan, ROWS, WIDTH)
    model = net.Detector()
    loss = net.objective(model(features), truth)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.layers[-1].weight.grad.flatten(1).abs().sum(1).min() > 0


def test_targets_and_decoding_recover_crossing_trajectories():
    scan = simple_scan()
    scan.shift[0] = -4.5
    labels = torch.tensor(
        [
            [
                [13.2, 1.08, 26.3, 0.29, 12.5],
                [30.4, -2.5, 15.1, -1.7, 85.0],
                [18, 3, 14, 2, 0],
            ]
        ]
    )
    center, _, fields = net.targets(labels, scan, ROWS, WIDTH)
    assert center.sum() == 2
    logits = torch.where(center, 20.0, -20.0)
    prediction = torch.cat((logits[:, None], fields), dim=1)
    (detected,) = net.decode(prediction, scan, 0.5)
    torch.testing.assert_close(detected[detected[:, 0].argsort(), :5], labels[0, :2])


def test_empty_patch_supplies_negative_training_signal():
    scan = simple_scan()
    labels = torch.zeros(1, 3, 5)
    truth = net.targets(labels, scan, ROWS, WIDTH)
    assert not truth[0].any()
    logits = torch.full((1, 6, ROWS, WIDTH), -2.5, requires_grad=True)
    loss = net.objective(logits, truth)
    loss.backward()
    assert torch.all(logits.grad[:, 0] > 0)
    assert not logits.grad[:, 1:].any()
    assert len(net.decode(logits, scan, 0.5)[0]) == 0


def test_save_and_reload_all_parameters(tmp_path):
    model = net.Detector().eval()
    x = inputs(Simulator("cpu", 45).sample(3, 64))
    path = tmp_path / "weights.npz"
    net.save_detector(path, model, 0.42)
    loaded, threshold = net.load_detector(path)
    assert threshold == 0.42
    torch.testing.assert_close(model(x), loaded(x))
    examples = evaluate(loaded, 5, 2, 3, "cpu")
    assert len(examples) == 6 and {e.increments for e in examples} == {64, 128}
    assert learning_rate(1, 1) > 0
    assert learning_rate(1, 8000) < learning_rate(300, 8000)
    assert learning_rate(8000, 8000) < learning_rate(300, 8000)


def isolated_peak():
    t = np.linspace(0, 1, 64)
    offset = np.arange(90) - (48 - 7 * t[:, None])
    phase = 2 * np.pi * np.arange(64) / 64 * (2 + 0.5 * t)
    z = 25 * np.exp(1j * phase[:, None]) / (1 + (offset / 1.7) ** 2)
    return Spectrum(z, 9.0, 0.008, 116.0, 0.5, 2100.0, 0.0, h_obs=600, n_obs=60)


@pytest.mark.parametrize("direct", [True, False])
def test_estimator_refines_only_neural_detections(monkeypatch, tmp_path, direct):
    def no_search(*args, **kwargs):
        pytest.fail("A learned run must not fall back to analytical peak search")

    initial = Seed(48.5, 41.5, 1.96, 2.58, 25, 0.85)
    proposed = [initial]
    monkeypatch.setattr("nmr_tracks.estimator.search", no_search)
    monkeypatch.setattr("nmr_tracks.neural.detect", lambda *args: (proposed, 0.35))
    s = isolated_peak()
    options = dict(weights="dummy.npz", neural_only=direct, auto_phase=False)
    result = estimate(s, **options)
    assert len(result.peaks) == 1
    peaks = result.peaks[0]
    assert peaks.neural_score == 0.85
    if direct:
        np.testing.assert_array_equal(peaks.params[:4], [48.5, 41.5, 1.96, 2.58])
    else:
        np.testing.assert_allclose(peaks.params[:4], [48, 41, 2, 2.5], atol=0.06)
    assert result.coordinates().shape == (1, 64, 2)
    assert result.score_threshold == 0.35
    source = tmp_path / "source.ft1"
    s.signal.tofile(source)
    raw = scan_from_result(result, source)
    assert raw.tracks[0]["neural_score"] == 0.85
    raw.save(tmp_path / "raw")
    loaded = read_scan(tmp_path / "raw", "raw")
    assert loaded.tracks[0]["neural_score"] == 0.85
    np.testing.assert_array_equal(loaded.positions(0), result.coordinates()[:, 0])
    proposed.clear()
    empty = estimate(s, **options)
    assert empty.coordinates().shape == (0, 64, 2)
    np.testing.assert_array_equal(empty.prediction, 0)


def test_signal_validation_keeps_the_learned_detector_and_settings(monkeypatch):
    observed = []

    def detect(spectrum, schedule, weights, threshold):
        assert weights == "dummy.npz" and threshold == 0.6
        observed.append(np.any(spectrum.signal, axis=1))
        return [Seed(48, 41, 2, 2.5, 25, 0.85)], threshold

    monkeypatch.setattr("nmr_tracks.neural.detect", detect)
    s = isolated_peak()
    result = estimate(
        s, weights="dummy.npz", neural_only=True, score_threshold=0.6, auto_phase=False
    )
    check = validate_signal(s, result, folds=2)
    original, first, second = observed
    assert original.all() and first.sum() == second.sum() == 32
    np.testing.assert_array_equal(first ^ second, original)
    np.testing.assert_array_equal(check.recovery, [1.0])


def test_empty_checkpoint_prediction_and_invalid_options(tmp_path):
    s = isolated_peak()
    path = tmp_path / "weights.npz"
    model = net.Detector()
    with torch.no_grad():
        model.layers[-1].weight.zero_()
        model.layers[-1].bias[0] = -15
    net.save_detector(path, model, 0.38)
    assert not estimate(s, weights=path).peaks
    for invalid in [
        dict(neural_only=True),
        dict(score_threshold=0.4),
        dict(weights=path, score_threshold=1.5),
        dict(weights=path, residual_threshold=0),
        dict(weights=path, neural_only=True, residual_threshold=0.1),
        dict(weights=path, fixed_candidates=True, residual_threshold=0.1),
        dict(residual_threshold=0.2),
        dict(weights=path, fixed_n=True),
    ]:
        with pytest.raises(ValueError):
            estimate(s, **invalid)


@pytest.mark.parametrize("cutoff", [None, 0.67])
@pytest.mark.parametrize("residual", [None, 0.2])
def test_second_pass_masks_unobserved_pairs_and_keeps_its_score(
    monkeypatch, cutoff, residual
):
    s = isolated_peak()
    s.signal[:] += 0.7 * np.roll(s.signal, -24, axis=1)
    s.signal[::5] = 0
    calls = []

    def detect(spectrum, schedule, weights, threshold):
        assert np.all(spectrum.signal[::5] == 0)
        calls.append(threshold)
        if len(calls) == 1:
            return [Seed(48, 41, 2, 2.5, 25, 0.9)], threshold or 0.57
        assert np.linalg.norm(spectrum.signal[:, 40:51]) < 0.1 * np.linalg.norm(
            s.signal[:, 40:51]
        )
        return [Seed(24, 17, 2, 2.5, 17.5, threshold + 0.03)], threshold

    monkeypatch.setattr("nmr_tracks.neural.detect", detect)
    result = estimate(
        s,
        weights="dummy.npz",
        auto_phase=False,
        score_threshold=cutoff,
        residual_threshold=residual,
    )
    expected = residual or cutoff or 0.15
    assert calls == [cutoff, expected]
    assert result.residual_threshold == expected
    assert result.fit_options["residual_threshold"] == residual
    assert [p.detection_pass for p in result.peaks] == [1, 2]
    assert result.peaks[1].neural_score == pytest.approx(expected + 0.03)
    assert np.linalg.norm(result.prediction[::5]) > 0
