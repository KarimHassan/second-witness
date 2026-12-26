import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    """Minimal concrete model with cor(0) = 1 and cor(h) -> 0 for large h."""

    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


def test_default_var():
    model = Gau()
    # documented default: var = 1.0
    assert model.var == pytest.approx(1.0)


@pytest.mark.parametrize("var", [1e-4, 0.5, 1.0, 2.5, 1234.5])
def test_var_returns_given_value(var):
    model = Gau(var=var)
    # variance of the model = the var passed in
    assert model.var == pytest.approx(var)


def test_var_is_float_for_integer_input():
    model = Gau(var=3)
    assert isinstance(model.var, float)
    # float(3) = 3.0
    assert model.var == pytest.approx(3.0)


def test_var_positional_argument():
    # signature order is (dim, var, ...)
    model = Gau(2, 4.5)
    # second positional argument = 4.5
    assert model.var == pytest.approx(4.5)


@pytest.mark.parametrize("nugget", [0.0, 0.3, 10.0])
def test_var_excludes_nugget(nugget):
    model = Gau(var=2.0, nugget=nugget)
    # the nugget is not included in var, so var stays 2.0
    assert model.var == pytest.approx(2.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_var_independent_of_dim(dim):
    model = Gau(dim=dim, var=1.7)
    # dimension does not change the given variance: 1.7
    assert model.var == pytest.approx(1.7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"len_scale": 25.0},
        {"len_scale": [10.0, 5.0, 2.0]},
        {"anis": [0.5, 0.2], "angles": [0.3, 0.2, 0.1]},
        {"integral_scale": 7.0},
        {"rescale": 3.0},
        {"latlon": True},
        {"latlon": True, "geo_scale": 6371.0},
        {"temporal": True, "spatial_dim": 2},
    ],
)
def test_var_independent_of_other_arguments(kwargs):
    model = Gau(var=2.2, **kwargs)
    # none of these arguments is a variance, so var stays 2.2
    assert model.var == pytest.approx(2.2)


def test_covariance_at_zero_lag_equals_var():
    model = Gau(var=2.5, len_scale=4.0, nugget=0.7)
    # C(0) = var * cor(0) = 2.5 * 1 = 2.5 (nugget-free covariance)
    assert model.cov_axis(0.0) == pytest.approx(2.5)


def test_covariance_divided_by_correlation_equals_var():
    model = Gau(var=3.5, len_scale=2.0)
    r = np.array([0.1, 0.5, 1.0])
    # C(r) = var * rho(r), so C(r) = 3.5 * rho(r)
    np.testing.assert_allclose(model.cov_axis(r), 3.5 * model.cor_axis(r))


def test_variogram_far_field_equals_var_without_nugget():
    model = Gau(var=1.8, len_scale=1.0)
    # gamma(r -> inf) = var - C(inf) = 1.8 - 0 = 1.8
    assert model.vario_axis(1e3) == pytest.approx(1.8)


def test_reading_var_does_not_change_it():
    model = Gau(var=0.9)
    first = model.var
    second = model.var
    # both reads give the constructed value 0.9
    assert first == pytest.approx(0.9)
    assert second == pytest.approx(0.9)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", expected "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.
# NOT SETTLED: `var` is shown only as a readable property; should it also be assignable after construction, and if so with what validation?
