import numpy as np
import pytest

from nmr_tracks.temperature import infer_schedule


def moving_traces(fraction):
    rng = np.random.default_rng(16)
    x = np.arange(160)
    data = rng.normal(0, 0.02, (len(fraction), len(x))).astype(complex)
    for center, shift in [(32, 9), (57, 8), (92, 8.5), (133, 9.5)]:
        u = (x - center + shift * fraction[:, None]) / 1.8
        phase = rng.uniform(-np.pi, np.pi, (len(fraction), 1))
        data += np.exp(1j * phase) / (1 + u**2)
    return data


@pytest.mark.parametrize("kind", ["exponential", "cycle"])
def test_schedule_from_unlabelled_signal(kind):
    t = np.linspace(0, 1, 80)
    g = 1 - np.exp(-((t / 0.16) ** 1.3))
    if kind == "cycle":
        g *= np.exp(-((np.maximum(t - 0.56, 0) / 0.14) ** 1.5))
    g /= g.max()
    traces = moving_traces(g)
    schedule = infer_schedule(traces, kind)
    assert schedule.shift == pytest.approx(-8.75, abs=0.5)
    np.testing.assert_allclose(schedule.fraction, g, atol=0.04)
    automatic = infer_schedule(traces, "auto")
    assert automatic.kind == kind
    np.testing.assert_array_equal(automatic.fraction, schedule.fraction)


@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_auto_profile_keeps_a_ramp_for_linear_or_weak_motion(scale):
    t = np.linspace(0, 1, 64)
    schedule = infer_schedule(moving_traces(t * scale), "auto")
    assert schedule.kind == "linear"
    np.testing.assert_array_equal(schedule.fraction, t)


def test_schedule_override_and_invalid_inputs():
    g = np.linspace(0, 1, 64) ** 2
    data = moving_traces(g)
    np.testing.assert_array_equal(infer_schedule(data, fraction=g).fraction, g)
    with pytest.raises(ValueError, match="exactly 64"):
        infer_schedule(data, fraction=g[:-1])
    with pytest.raises(ValueError, match="Too little"):
        infer_schedule(moving_traces(np.zeros(64)), "exponential")
