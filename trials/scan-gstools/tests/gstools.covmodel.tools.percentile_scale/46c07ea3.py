import numpy as np
import pytest

from gstools import Exponential, Gaussian, Linear, Spherical
from gstools.covmodel.tools import percentile_scale

# All models use nugget=0, so "the variance" is unambiguous.
# rescale=1.0 fixes the correlation functions used in the arithmetic below.


def test_exponential_default_percentile():
    model = Exponential(dim=1, var=1.0, len_scale=1.0, rescale=1.0)
    # 1 - exp(-r) = 0.9  ->  r = -ln(0.1) = ln(10) = 2.302585
    assert percentile_scale(model) == pytest.approx(np.log(10.0), rel=1e-5)


@pytest.mark.parametrize("per", [0.01, 0.25, 0.5, 0.75, 0.99])
def test_exponential_percentiles(per):
    model = Exponential(dim=2, var=3.0, len_scale=5.0, rescale=1.0)
    # 3 * (1 - exp(-r / 5)) = per * 3  ->  r = -5 * ln(1 - per)
    expected = -5.0 * np.log(1.0 - per)
    assert percentile_scale(model, per) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("per", [0.1, 0.5, 0.9])
def test_gaussian_percentiles(per):
    model = Gaussian(dim=3, var=2.0, len_scale=4.0, rescale=1.0)
    # 2 * (1 - exp(-(r / 4)^2)) = per * 2  ->  r = 4 * sqrt(-ln(1 - per))
    expected = 4.0 * np.sqrt(-np.log(1.0 - per))
    assert percentile_scale(model, per) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("per", [0.2, 0.5, 0.9])
def test_linear_percentiles(per):
    model = Linear(dim=1, var=2.5, len_scale=10.0, rescale=1.0)
    # 2.5 * (r / 10) = per * 2.5  ->  r = 10 * per
    expected = 10.0 * per
    assert percentile_scale(model, per) == pytest.approx(expected, rel=1e-5)


def test_spherical_half_length():
    model = Spherical(dim=3, var=4.0, len_scale=8.0, rescale=1.0)
    # h = r / 8, gamma / var = 1.5 h - 0.5 h^3
    # h = 0.5: 0.75 - 0.0625 = 0.6875  ->  r = 0.5 * 8 = 4
    assert percentile_scale(model, 0.6875) == pytest.approx(4.0, rel=1e-5)


@pytest.mark.parametrize("var", [0.01, 1.0, 100.0])
def test_independent_of_variance(var):
    model = Exponential(dim=1, var=var, len_scale=2.0, rescale=1.0)
    # var cancels: r = -2 * ln(1 - 0.5) = 2 * ln(2) = 1.386294
    expected = 2.0 * np.log(2.0)
    assert percentile_scale(model, 0.5) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("len_scale", [0.01, 1.0, 1000.0])
def test_scales_with_len_scale(len_scale):
    model = Exponential(dim=1, len_scale=len_scale, rescale=1.0)
    # r = -len_scale * ln(1 - 0.9) = len_scale * ln(10)
    expected = len_scale * np.log(10.0)
    assert percentile_scale(model, 0.9) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("cls", [Exponential, Gaussian, Spherical])
@pytest.mark.parametrize("per", [0.3, 0.9])
def test_variogram_reaches_percentile_with_default_rescale(cls, per):
    model = cls(dim=2, var=1.7, len_scale=3.0)
    result = percentile_scale(model, per)
    # by definition: gamma(result) = per * var = per * 1.7
    assert model.variogram(result) == pytest.approx(per * 1.7, rel=1e-5)


@pytest.mark.parametrize("per", [-0.5, 0.0, 1.0, 1.5])
def test_percentile_outside_open_interval_raises(per):
    model = Exponential(dim=1)
    with pytest.raises(ValueError):
        percentile_scale(model, per)


# NOT SETTLED: with a nonzero nugget, is the target gamma(r) = per * var, or gamma(r) = nugget + per * var (or per * sill)?
