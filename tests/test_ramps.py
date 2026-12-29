"""Check identifiability of the shared onset lag on unlabelled ramps."""

import numpy as np
import pytest

from benchmarks.robustness.ramps import fit_lag, response


@pytest.mark.parametrize("pairs", (64, 128))
def test_lag_is_identifiable_despite_outliers_and_masked_rows(pairs):
    t = np.arange(pairs)
    observed = t % 5 != 2
    g = response(t, 4.5)
    slopes = np.linspace(-9, 9, 16)[:, None]
    curves = 100 + slopes * g
    curves[:3] = 100 + slopes[:3] * response(t, 0)
    curves[:, ~observed] = -1e5
    assert g[0] == 0 and g[-1] == 1
    assert np.all(np.diff(g) > 0)
    assert fit_lag(curves, observed) == pytest.approx(4.5, abs=1e-4)
    assert fit_lag(curves[:5], observed) == 0
    assert fit_lag(100 + slopes * response(t, 0), observed) == 0


def test_missing_both_ends_and_stationary_sites():
    t = np.arange(64)
    observed = (t > 4) & (t < 61)
    curves = np.broadcast_to(response(t, 5), (10, 64)).copy()
    curves[0] = 3
    curves[1] = -curves[1]
    curves[:, ~observed] = np.nan
    assert fit_lag(curves, observed) == pytest.approx(5, abs=1e-4)
    assert fit_lag(curves, t > 56) == 0
    assert fit_lag(np.ones_like(curves), observed) == 0
