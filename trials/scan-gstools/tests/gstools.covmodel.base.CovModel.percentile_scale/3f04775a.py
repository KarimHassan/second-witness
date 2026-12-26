import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


class Exp(CovModel):
    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float))


class Lin(CovModel):
    def cor(self, h):
        return np.maximum(1.0 - np.asarray(h, dtype=float), 0.0)


REL = 1e-4


@pytest.mark.parametrize("per", [0.01, 0.1, 0.5, 0.9, 0.99])
def test_exponential_percentiles(per):
    model = Exp(dim=2, len_scale=2.0, rescale=1.0)
    # var * (1 - exp(-r/2)) = per * var  ->  r = -2 * ln(1 - per)
    expected = -2.0 * np.log(1.0 - per)
    assert model.percentile_scale(per) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("per", [0.1, 0.5, 0.9, 0.99])
def test_gaussian_percentiles(per):
    model = Gau(dim=3, len_scale=5.0, rescale=1.0)
    # 1 - exp(-(r/5)^2) = per  ->  r = 5 * sqrt(-ln(1 - per))
    expected = 5.0 * np.sqrt(-np.log(1.0 - per))
    assert model.percentile_scale(per) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("per", [0.2, 0.5, 0.8])
def test_linear_percentiles(per):
    model = Lin(dim=1, len_scale=10.0, rescale=1.0)
    # 1 - (1 - r/10) = per  ->  r = 10 * per
    expected = 10.0 * per
    assert model.percentile_scale(per) == pytest.approx(expected, rel=REL)


def test_default_percentile_is_90_percent():
    model = Exp(len_scale=3.0, rescale=1.0)
    # r = -3 * ln(1 - 0.9) = 3 * ln(10) = 6.907755...
    expected = 3.0 * np.log(10.0)
    assert model.percentile_scale() == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("var", [0.01, 1.0, 7.5, 1000.0])
def test_independent_of_variance(var):
    model = Exp(var=var, len_scale=4.0, rescale=1.0)
    # var cancels: var * (1 - exp(-r/4)) = 0.5 * var  ->  r = 4 * ln(2)
    expected = 4.0 * np.log(2.0)
    assert model.percentile_scale(0.5) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("len_scale", [0.001, 0.1, 1.0, 100.0, 10000.0])
def test_scales_with_len_scale(len_scale):
    model = Exp(len_scale=len_scale, rescale=1.0)
    # r = len_scale * ln(10)
    expected = len_scale * np.log(10.0)
    assert model.percentile_scale(0.9) == pytest.approx(expected, rel=REL)


def test_rescale_divides_len_scale():
    model = Exp(len_scale=6.0, rescale=3.0)
    # rescaled length = 6 / 3 = 2  ->  r = 2 * ln(2)
    expected = 2.0 * np.log(2.0)
    assert model.percentile_scale(0.5) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_independent_of_dimension(dim):
    model = Gau(dim=dim, len_scale=2.0, rescale=1.0)
    # r = 2 * sqrt(-ln(1 - 0.5)) = 2 * sqrt(ln 2)
    expected = 2.0 * np.sqrt(np.log(2.0))
    assert model.percentile_scale(0.5) == pytest.approx(expected, rel=REL)


def test_isotropic_scale_ignores_anisotropy_and_rotation():
    model = Exp(dim=3, len_scale=[8.0, 4.0, 2.0], angles=[0.3, 0.2, 0.1], rescale=1.0)
    # isotropic model uses the main length scale 8  ->  r = 8 * ln(2)
    expected = 8.0 * np.log(2.0)
    assert model.percentile_scale(0.5) == pytest.approx(expected, rel=REL)


def test_variogram_at_result_reaches_fraction_of_variance():
    model = Gau(var=2.5, len_scale=3.0, rescale=1.0)
    r = model.percentile_scale(0.7)
    # target = 0.7 * 2.5 = 1.75
    assert np.ravel(model.variogram(r))[0] == pytest.approx(1.75, rel=REL)


def test_follows_updated_len_scale():
    model = Exp(len_scale=1.0, rescale=1.0)
    model.len_scale = 5.0
    # r = 5 * ln(2)
    expected = 5.0 * np.log(2.0)
    assert model.percentile_scale(0.5) == pytest.approx(expected, rel=REL)


# LOOKS WRONG: the `anis_bounds` property is documented as "Bounds for the nugget", but I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: with a nonzero nugget, "percentile of the variance is reached by the variogram" can mean variogram(r) = per * var or variogram(r) = nugget + per * var; which one is intended?
# NOT SETTLED: with latlon=True, is the returned distance a great-circle distance or the chordal (Yadrenko) distance, and is it expressed in geo_scale units?
