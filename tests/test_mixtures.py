"""Verify mixed training by replaying the two component streams independently."""

import pytest

from nmr_learning.mixtures import Mixture, settings


@pytest.mark.parametrize(
    "fraction, size, simulation, amplitude",
    [
        (0.25, 16, "legacy", "variable"),
        (0.25, 16, "calibrated", "intrinsic"),
        (0.99, 16, "calibrated", "variable"),
        (-1, 16, "calibrated", "variable"),
        (float("nan"), 16, "calibrated", "variable"),
    ],
)
def test_invalid_augmentation(fraction, size, simulation, amplitude):
    with pytest.raises(ValueError):
        settings(fraction, size, simulation, amplitude)


@pytest.mark.parametrize("temporal", [False, True])
def test_training_only_mixture_leaves_the_evaluation_scenario_intact(temporal):
    pytest.importorskip("torch")
    from nmr_learning.sequence_data import SeriesSimulator
    from nmr_learning.synthetic import Simulator
    from nmr_learning.train import scenario_settings, training_stream

    factory = SeriesSimulator if temporal else Simulator
    scenario, report = scenario_settings(
        "temporal" if temporal else "detector", "curved", "variable", "calibrated", None
    )
    generator = factory("cpu", 103, **scenario)
    assert training_stream(generator, 103, 32, None, report) is generator
    assert "augmentation" not in report
    mixed = training_stream(generator, 103, 32, 0.25, report)
    assert mixed.count == 8
    assert mixed.calibrated is generator
    assert mixed.legacy.simulation == "legacy"
    assert mixed.legacy.trajectory == mixed.calibrated.trajectory == "curved"
    assert report["augmentation"] == settings(0.25, 32, "calibrated", "variable")
    validation = factory("cpu", 104, **scenario)
    assert validation.simulation == "calibrated"
    assert generator.calibration is validation.calibration


@pytest.mark.parametrize("temporal", [False, True])
def test_mixed_training_preserves_both_sources_and_labels(temporal):
    torch = pytest.importorskip("torch")
    from nmr_learning.network import targets
    from nmr_learning.sequence_data import SeriesSimulator
    from nmr_learning.synthetic import Simulator
    from nmr_learning.train import inputs

    factory = SeriesSimulator if temporal else Simulator
    policy = settings(0.25, 12, "calibrated", "variable")
    mixed = Mixture(factory("cpu", 425), 425, policy)
    assert policy["legacy_count"] == 3
    assert policy["calibrated_count"] == 9
    assert policy["selection"] == "calibrated"
    calibrated = factory("cpu", 425)
    legacy = factory("cpu", 425, simulation="legacy")
    for n in (64, 128):
        batch = mixed.sample(12, n)
        a, b = calibrated.sample(9, n), legacy.sample(3, n)
        for key in ("profile", "true_fraction"):
            expected = torch.cat((getattr(a, key), getattr(b, key)))
            torch.testing.assert_close(getattr(batch, key), expected, rtol=0, atol=0)
        if temporal:
            for key in ("inputs", "targets", "observed", "path", "envelope"):
                torch.testing.assert_close(
                    getattr(batch, key), torch.cat((getattr(a, key), getattr(b, key)))
                )
            torch.testing.assert_close(batch.h_step[:9], a.h_step)
            torch.testing.assert_close(batch.h_step[9:], torch.full((3,), 0.00782))
        else:
            features = inputs(batch)
            torch.testing.assert_close(features, torch.cat((inputs(a), inputs(b))))
            torch.testing.assert_close(batch.scan.h_step[:9], a.scan.h_step)
            torch.testing.assert_close(batch.scan.h_step[9:], torch.full((3,), 0.00782))
            center, distance, fields = targets(batch.labels, batch.scan, 32, 48)
            for x, selected in ((a, slice(0, 9)), (b, slice(9, 12))):
                k = x.labels.shape[1]
                for key in ("path", "envelope", "labels"):
                    torch.testing.assert_close(
                        getattr(batch, key)[selected, :k], getattr(x, key)
                    )
                assert torch.count_nonzero(batch.labels[selected, k:]) == 0
                expected = targets(x.labels, x.scan, 32, 48)
                torch.testing.assert_close(center[selected], expected[0])
                torch.testing.assert_close(distance[selected], expected[1])
                mask = distance[selected] < 3
                torch.testing.assert_close(
                    fields[selected].transpose(0, 1)[:, mask],
                    expected[2].transpose(0, 1)[:, mask],
                )
