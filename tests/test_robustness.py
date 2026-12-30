"""Check the development design, original scoring rules and inference ensembles."""

from dataclasses import replace
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.robustness import blend, calibration, fits, run, score, simulate
from nmr_learning.calibration import load_calibration


def test_splits_are_disjoint_and_match_the_existing_internal_split():
    development = run.experiments("development")
    checks = run.experiments("check")
    assert len(development) == 21
    assert len(checks) == 19
    assert len({exp.name for exp in [*development, *checks]}) == 40
    assert sum(e.control for e in checks) == sum(e.control for e in development) == 8
    with pytest.raises(ValueError):
        run.experiments("unknown")


def test_only_gap_controls_change():
    original = load_calibration()
    for name in ("gap33", "gap67", "scatter25", "block25"):
        candidate = calibration.treatment(name)
        assert candidate.sha256 != original.sha256
        assert (
            replace(
                candidate,
                id=original.id,
                gaps=original.gaps,
                source=original.source,
                training=replace(candidate.training, gap_probability=0.1),
            )
            == original
        )
        if name in ("gap33", "gap67"):
            assert candidate.gaps == original.gaps
        elif name == "scatter25":
            assert candidate.gaps.block_fraction == 0
            assert candidate.gaps.scatter_fraction == 0.2
        else:
            assert candidate.gaps.block_fraction == 0.2
            assert candidate.gaps.scatter_fraction == 0
            assert candidate.training == calibration.treatment("scatter25").training
    assert calibration.treatment("gap33").training.gap_probability == 1 / 3
    assert calibration.treatment("gap67").training.gap_probability == 2 / 3


def test_fit_policies_use_strict_score_and_separate_support():
    quality = [dict(score=q, support=s) for q, s in ((0.5, 15), (0.3, 41), (0.51, 15))]
    choices = fits.policies(quality)
    assert choices["standard"].tolist() == [False, False, True]
    assert choices["score30"].tolist() == [True, False, True]
    assert choices["supported"].tolist() == [False, True, True]
    assert choices["all"].all()


def test_training_variants_separate_sampling_from_the_signal_model():
    from nmr_learning.acquisition import draw, protocol

    def population(name):
        config = calibration.treatment(name)
        p = protocol("PDZ", "linear", 64, start_c=25, hot_c=37.7, calibration=config)
        return draw(p, np.random.default_rng(1282))

    base = population("gap33")
    weighted = population("pdz-weight")
    intensity = population("intensity")
    curved = population("curvature")
    for pop in (weighted, intensity, curved):
        np.testing.assert_array_equal(pop.temperature, base.temperature)
        np.testing.assert_array_equal(pop.coupling, base.coupling)
        assert pop.protocol.calibration.gaps == base.protocol.calibration.gaps
    np.testing.assert_array_equal(weighted.path, base.path)
    np.testing.assert_array_equal(weighted.height, base.height)
    np.testing.assert_array_equal(intensity.path, base.path)
    assert not np.array_equal(intensity.height, base.height)
    np.testing.assert_array_equal(curved.height, base.height)
    np.testing.assert_allclose(curved.path[:, [0, -1]], base.path[:, [0, -1]])
    assert not np.array_equal(curved.path[:, 32], base.path[:, 32])
    for protein in ("GB3", "PDZ", "GB1"):
        expected = np.array(base.protocol.calibration.protein[protein].bend_scale)
        actual = curved.protocol.calibration.protein[protein].bend_scale
        np.testing.assert_allclose(actual, 3 * expected)


def test_masked_tests_keep_the_underlying_tracks_and_use_disjoint_seeds():
    screen = list(simulate.cases("screen"))
    confirm = list(simulate.cases("confirm"))
    assert len(screen) == 120
    assert len(confirm) == 360
    assert not {c[2] for c in screen} & {c[2] for c in confirm}
    full, gaps, held = [simulate.sample(c) for c in islice(screen, 3)]
    for s, t, _ in (gaps, held):
        np.testing.assert_array_equal(full[1].path, t.path)
        observed = np.any(s.signal, axis=1)
        assert 0 < observed.sum() < len(s.signal)
        np.testing.assert_allclose(
            s.signal[observed] * s.noise, full[0].signal[observed] * full[0].noise
        )
    assert not {c["seed"] for c in simulate.cases("stress")} & {
        c["seed"] for c in simulate.cases("voigt")
    }


def test_reference_study_pairs_populations_and_uses_only_starting_controls():
    cases = list(simulate.cases("anchored"))
    assert len(cases) == 24 * 3 * 3
    old_seeds = {r[2] for s in ("screen", "confirm") for r in simulate.cases(s)}
    assert old_seeds.isdisjoint(r[2] for r in cases)
    for i in range(0, len(cases), 3):
        group = cases[i : i + 3]
        assert len({(e.name, seed) for e, _, seed, _ in group}) == 1
        assert [row[-1] for row in group] == ["free", "list", "list-ft1"]
        exp = group[0][0]
        assert not exp.control
        assert simulate.references(exp, "free") == {}
        named = simulate.references(exp, "list")
        full = simulate.references(exp, "list-ft1")
        assert named == {"reference_list": full["reference_list"]}
        assert full["reference_ft1"] == simulate.controls()[exp.protein, exp.start]
        assert full["reference_ft1"].parent != exp.path


def test_full_path_hits_require_both_axes_and_all_pairs():
    path = np.zeros((3, 8, 2))
    path[:, :, 0] = np.arange(3)[:, None]
    truth = SimpleNamespace(path=path.copy(), height=np.ones((3, 8)))
    height = truth.height.copy()
    path[0, -1, 1] = 0.16
    height[1] = 1.11
    assert simulate.counts(path, height, truth) == dict(
        matching="start_only",
        true=3,
        predicted=3,
        assigned=3,
        hits=2,
        height_hits=1,
        listed=3,
        listed_assigned=3,
        listed_hits=2,
    )


def test_listed_recall_matches_only_given_starts_and_keeps_misses():
    # An unlisted truth has a closer start to the only prediction.
    path = np.array(
        [
            [[8, 118], [8.2, 118]],
            [[8.01, 118], [7.8, 118]],
            [[8.5, 118], [8.4, 118]],
        ]
    )
    truth = SimpleNamespace(
        path=path, height=np.ones((3, 2)), named=np.array([True, False, True])
    )
    predicted = np.array([[[8.01, 118], [8.2, 118]]])
    stats = simulate.counts(predicted, truth.height[:1], truth)
    assert stats["assigned"] == 1 and stats["hits"] == 0
    assert stats["listed"] == 2
    assert stats["listed_hits"] == stats["listed_assigned"] == 1
    assert simulate.pooled([stats])["listed_recall"] == 0.5
    other = dict(stats, matching="different")
    with pytest.raises(ValueError, match="matching rules"):
        simulate.pooled([stats, other])


def test_comparison_rejects_different_held_out_samples():
    fold = dict(energy="10", error="4", inputs="same", withheld="2", control="False")
    before = SimpleNamespace(folds={("test", i): fold for i in range(5)})
    after = SimpleNamespace(folds={k: dict(fold, error="1") for k in before.folds})
    assert list(score.hidden_changes(before, after))[0][
        "difference_pp"
    ] == pytest.approx(30)
    after.folds["test", 1]["inputs"] = "different"
    with pytest.raises(ValueError, match="Unpaired"):
        list(score.hidden_changes(before, after))


@pytest.mark.parametrize("network", ["detector", "temporal"])
def test_wide_checkpoint_is_the_mean_of_the_individual_predictions(tmp_path, network):
    torch = pytest.importorskip("torch")
    from nmr_learning import network as detection
    from nmr_learning import sequence

    paths, models = [], []
    for i, width in enumerate((8, 12)):
        path = tmp_path / f"{i}.npz"
        paths.append(path)
        if network == "detector":
            model = detection.Detector(width)
            detection.save_detector(path, model, 0.42 + 0.1 * i)
        else:
            model = sequence.TrajectoryNet(width)
            sequence.save(path, model)
        models.append(model.eval())
    folder = tmp_path / "joined"
    blend.export(network, paths, [0.25, 0.75], folder)
    if network == "detector":
        combined, threshold = detection.load_detector(folder / "detector.npz")
        assert threshold == pytest.approx(0.495)
        x = torch.randn(1, 80, 5, 7)
    else:
        combined = sequence.load(folder / "trajectory.npz")
        x = torch.randn(2, 39, 64)
    with torch.inference_mode():
        expected = 0.25 * models[0](x) + 0.75 * models[1](x)
        torch.testing.assert_close(combined(x), expected)
    with pytest.raises(ValueError, match="positive shares"):
        blend.combine(models, [1.0, 0.1])
