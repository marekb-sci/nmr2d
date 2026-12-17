import numpy as np
import pytest

from nmr_tracks import Spectrum
from nmr_tracks.detection import Seed
from nmr_tracks.fit import Model, line_shape
from nmr_tracks.temperature import infer_schedule


def test_pseudo_voigt_half_width():
    z = np.array([-1, 0, 1])
    for fraction in [0.0, 0.3, 0.7, 1.0]:
        np.testing.assert_allclose(line_shape(z, fraction).values, [0.5, 1, 0.5])


@pytest.mark.parametrize("fixed_n", [False, True])
def test_gauss_newton_against_finite_differences(fixed_n):
    rng = np.random.default_rng(42)
    data = rng.normal(size=(24, 50)) + 1j * rng.normal(size=(24, 50))
    data[8:11] = 0
    s = Spectrum(data, 10, 0.008, 117, 1.5, 2100, 0.5)
    model = Model(s, infer_schedule(data), fixed_n=fixed_n)
    peak = model.new_peak(Seed(20, 25, -2, 0.6, 8))
    peak.params[4:9] = [1.5, 2.2, 0.07, 0.12, 0.62]
    local = data[:, peak.window]
    normal, rhs = model.equations(peak, local, sigma=0)
    weights = np.sqrt(model.weights[:, None])
    residual = ((local - model.render(peak)) * weights).ravel()
    derivatives = []
    step = 1e-5
    initial = peak.params.copy()
    for i in range(len(initial)):
        peak.params[i] = initial[i] + step
        plus = model.render(peak)
        peak.params[i] = initial[i] - step
        minus = model.render(peak)
        peak.params[i] = initial[i]
        derivatives.append(((plus - minus) * weights / (2 * step)).ravel())
    jac = np.array(derivatives)
    np.testing.assert_allclose(normal, (jac.conj() @ jac.T).real, atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(rhs, (jac.conj() @ residual).real, atol=2e-6, rtol=1e-6)
