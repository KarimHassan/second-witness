import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Exponential correlation: cor(h) = exp(-h)."""

    def cor(self, h):
        return np.exp(-h)


class Gau(CovModel):
    """Gaussian correlation: cor(h) = exp(-h^2)."""

    def cor(self, h):
        return np.exp(-(h**2))


# The chordal distance is r = 2 sin(zeta / 2), with zeta in radians
# for the default geo_scale. The default rescale of a user model is 1.


@pytest.mark.parametrize(
    "zeta, expected",
    [
        # r = 2 sin(pi/6) = 1, so 2 * exp(-1)
        (np.pi / 3, 2.0 * np.exp(-1.0)),
        # r = 2 sin(pi/4) = sqrt(2), so 2 * exp(-sqrt(2))
        (np.pi / 2, 2.0 * np.exp(-np.sqrt(2.0))),
        # r = 2 sin(pi/2) = 2, so 2 * exp(-2)
        (np.pi, 2.0 * np.exp(-2.0)),
    ],
)
def test_cov_yadrenko_uses_chordal_distance(zeta, expected):
    model = Exp(latlon=True, var=2.0, len_scale=1.0)
    assert model.cov_yadrenko(zeta) == pytest.approx(expected)


def test_cov_yadrenko_gaussian_model():
    model = Gau(latlon=True, var=3.0, len_scale=1.0)
    # r = sqrt(2), r^2 = 2, so 3 * exp(-2)
    assert model.cov_yadrenko(np.pi / 2) == pytest.approx(3.0 * np.exp(-2.0))


def test_cov_yadrenko_respects_len_scale():
    model = Exp(latlon=True, var=1.5, len_scale=2.0)
    # r = 1, h = 1 / 2, so 1.5 * exp(-0.5)
    assert model.cov_yadrenko(np.pi / 3) == pytest.approx(1.5 * np.exp(-0.5))


def test_cov_yadrenko_respects_rescale():
    model = Exp(latlon=True, var=1.0, len_scale=1.0, rescale=2.0)
    # len_scale / rescale = 1 / 2, r = 1, h = 2, so exp(-2)
    assert model.cov_yadrenko(np.pi / 3) == pytest.approx(np.exp(-2.0))


def test_cov_yadrenko_at_zero_is_var_without_nugget():
    model = Exp(latlon=True, var=2.0, nugget=0.5)
    # exp(0) * 2 = 2; the nugget is not part of the covariance
    assert model.cov_yadrenko(0.0) == pytest.approx(2.0)


def test_cov_yadrenko_away_from_zero_ignores_nugget():
    model = Exp(latlon=True, var=2.0, nugget=0.5)
    # r = 1, so 2 * exp(-1)
    assert model.cov_yadrenko(np.pi / 3) == pytest.approx(2.0 * np.exp(-1.0))


def test_cov_yadrenko_array_input():
    model = Exp(latlon=True, var=2.0)
    zeta = np.array([0.0, np.pi / 3, np.pi])
    # r = [0, 1, 2], so 2 * exp(-r)
    expected = np.array([2.0, 2.0 * np.exp(-1.0), 2.0 * np.exp(-2.0)])
    result = model.cov_yadrenko(zeta)
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected)


def test_cov_yadrenko_decreases_up_to_antipode():
    model = Exp(latlon=True)
    result = model.cov_yadrenko(np.linspace(0.0, np.pi, 20))
    # 2 sin(zeta / 2) increases on [0, pi], so exp(-r) decreases
    assert np.all(np.diff(result) < 0)


def test_cov_yadrenko_matches_cor_yadrenko():
    model = Gau(latlon=True, var=2.5, len_scale=0.7)
    zeta = np.array([0.1, 1.0, 2.5])
    # covariance = var * correlation
    np.testing.assert_allclose(
        model.cov_yadrenko(zeta), 2.5 * model.cor_yadrenko(zeta)
    )


def test_cov_yadrenko_complements_vario_yadrenko():
    model = Exp(latlon=True, var=2.0, nugget=0.5, len_scale=0.8)
    zeta = np.array([0.1, 1.0, 2.5])
    # for zeta > 0: covariance + variogram = sill = 2.0 + 0.5 = 2.5
    np.testing.assert_allclose(
        model.cov_yadrenko(zeta) + model.vario_yadrenko(zeta), 2.5
    )


def test_cov_yadrenko_zero_distance_with_geo_scale():
    model = Exp(latlon=True, var=4.0, len_scale=500.0, geo_scale=6371.0)
    # zero distance is zero in any unit, so the value is var = 4
    assert model.cov_yadrenko(0.0) == pytest.approx(4.0)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: the unit of `zeta` when `geo_scale` is not 1 is not stated; is it in radians, or in the same unit as `geo_scale` and `len_scale` (so that r = 2 * geo_scale * sin(zeta / (2 * geo_scale)))?
