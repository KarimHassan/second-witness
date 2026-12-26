import numpy as np
import pytest

from gstools import Exponential, Gaussian
from gstools.covmodel.tools import spectral_rad_pdf

MODELS = [Gaussian, Exponential]
DIMS = [1, 2, 3]


def _integrate_over_radii(model):
    # Midpoint rule on [0, inf) using r = tan(theta), dr = dtheta / cos(theta)^2.
    n = 20000
    step = (np.pi / 2) / n
    theta = (np.arange(n) + 0.5) * step
    r = np.tan(theta)
    pdf = spectral_rad_pdf(model, r)
    return np.sum(pdf / np.cos(theta) ** 2) * step


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
def test_returns_array_with_one_value_per_radius(model_cls, dim):
    model = model_cls(dim=dim, var=2.0, len_scale=1.5)
    r = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    result = spectral_rad_pdf(model, r)
    assert isinstance(result, np.ndarray)
    # 5 radii in, so 5 PDF values out
    assert result.shape == (5,)


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
def test_pdf_values_are_finite_and_non_negative(model_cls, dim):
    model = model_cls(dim=dim, var=2.0, len_scale=1.5)
    r = np.linspace(0.01, 20.0, 200)
    result = spectral_rad_pdf(model, r)
    # a probability density is never negative
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("len_scale", [0.5, 1.0, 3.0])
def test_pdf_integrates_to_one_over_radii(model_cls, dim, len_scale):
    model = model_cls(dim=dim, len_scale=len_scale)
    # total probability of a PDF over all radii [0, inf) = 1
    assert _integrate_over_radii(model) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
def test_pdf_stays_normalised_for_non_unit_variance(model_cls, dim):
    model = model_cls(dim=dim, var=4.0, len_scale=2.0)
    # total probability is 1 whatever the variance, not var = 4
    assert _integrate_over_radii(model) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
def test_each_value_depends_only_on_its_own_radius(model_cls, dim):
    model = model_cls(dim=dim, len_scale=1.5)
    r = np.array([0.2, 1.0, 3.0])
    forward = spectral_rad_pdf(model, r)
    backward = spectral_rad_pdf(model, r[::-1])
    # reversing the input radii reverses the output values
    np.testing.assert_allclose(backward, forward[::-1])


# LOOKS WRONG: the summary says "Spectral radians PDF", I would expect "Spectral radial PDF", because the input is described as radii and radians are a unit of angle.

# NOT SETTLED: no formula or Fourier convention is given for the PDF, so how should it be calculated from the model, and are the radii angular or ordinary wavenumbers?
