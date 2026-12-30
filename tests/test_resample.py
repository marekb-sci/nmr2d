"""Check that the reported sensitivity preserves whole experimental units."""

import numpy as np
import pytest

from benchmarks.robustness import resample


def test_replicates_preserve_the_number_of_scans_of_each_protein():
    labels = np.array(["a", "b", "c", "a", "a", "b"])
    draws = resample.indices(labels, draws=20)
    np.testing.assert_array_equal(draws[0], np.arange(len(labels)))
    np.testing.assert_array_equal(labels[draws], np.tile(labels, (21, 1)))
    np.testing.assert_array_equal(draws, resample.indices(labels, draws=20))
    assert np.unique(draws, axis=0).shape[0] > 1


def test_displacement_statistics_recompute_correlations_after_resampling():
    x = np.array([[0, -2, 1], [4, 6, 9], [2, 5, 6]], dtype=float)
    y = np.array([[2, -2, 0], [3, 5, 4], [1, 2, 3]], dtype=float)
    terms = [resample.shifts(a, b) for a, b in zip(x, y, strict=True)]
    draws = resample.indices([0, 0, 0], draws=20)
    mae, rho = resample.metrics(terms, draws)
    for i, ids in enumerate(draws):
        a = x[ids].ravel()
        b = y[ids].ravel()
        assert mae[i] == pytest.approx(np.mean(abs(a - b)))
        assert rho[i] == pytest.approx(np.corrcoef(a, b)[0, 1])


def test_simulated_replicates_keep_all_variants_of_one_population_together():
    a = dict(
        condition="curved-variable",
        seed=1,
        inputs="one",
        true=10,
        predicted=8,
        hits=6,
        height_hits=3,
    )
    b = dict(a, inputs="two", true=20, predicted=15, hits=12)
    rows = list(resample.simulated([a, b], [dict(a, hits=7), b]))
    assert len(rows) == 3
    for r in rows:
        assert r["units"] == 1
        assert r["p025"] == r["estimate"] == r["p975"]
    assert rows[0]["estimate"] == pytest.approx(200 / 53)
    separate = list(resample.simulated([a, b], [dict(a, hits=7), b]))
    assert rows == separate
    small = list(resample.simulated([a, b], [dict(a, hits=7), b], draws=30))
    assert all(r["samples"] == 30 for r in small)
    assert small[0]["estimate"] == rows[0]["estimate"]
    b["seed"] = 2
    alternative = list(resample.simulated([a, b], [dict(a, hits=7), b]))
    assert alternative[0]["p025"] < alternative[0]["estimate"] < alternative[0]["p975"]
