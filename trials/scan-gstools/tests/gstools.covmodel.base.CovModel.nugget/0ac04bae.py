import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Minimal user-defined model: cor(h) = exp(-h)."""

    def cor(self, h):
        return np.exp(-h)


def test_nugget_default_is_zero():
    # documented default: 0.0
    assert Exp().nugget == 0.0


@pytest.mark.parametrize("value", [0.0, 1e-8, 0.5, 3.0, 250.0])
def test_nugget_returns_constructor_value(value):
    # the property is the nugget that was passed in
    assert Exp(nugget=value).nugget == pytest.approx(value, rel=1e-12, abs=0)


def test_nugget_positional_argument():
    # signature order: dim, var, len_scale, nugget
    assert Exp(2, 1.5, 4.0, 0.25).nugget == pytest.approx(0.25)


def test_nugget_integer_input_returned_as_float():
    model = Exp(nugget=2)
    assert isinstance(model.nugget, float)
    assert model.nugget == 2.0


def test_nugget_can_be_reassigned():
    model = Exp(nugget=0.5)
    model.nugget = 1.75
    assert model.nugget == pytest.approx(1.75)


def test_nugget_is_not_included_in_var():
    model = Exp(var=2.0, nugget=0.5)
    assert model.var == pytest.approx(2.0)
    assert model.nugget == pytest.approx(0.5)


def test_nugget_unchanged_when_var_and_len_scale_change():
    model = Exp(var=2.0, len_scale=3.0, nugget=0.5)
    model.var = 7.0
    model.len_scale = 11.0
    assert model.nugget == pytest.approx(0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"dim": 2, "anis": 0.5, "angles": 0.3},
        {"len_scale": [4.0, 2.0, 1.0]},
        {"rescale": 5.0},
        {"latlon": True},
        {"temporal": True, "spatial_dim": 2},
    ],
)
def test_nugget_independent_of_geometry_options(kwargs):
    assert Exp(nugget=0.7, **kwargs).nugget == pytest.approx(0.7)


def test_nugget_contributes_to_sill():
    model = Exp(var=2.0, nugget=0.5)
    # sill = var + nugget = 2.0 + 0.5 = 2.5
    assert model.sill == pytest.approx(2.5)


def test_reassigned_nugget_updates_sill():
    model = Exp(var=2.0, nugget=0.5)
    model.nugget = 1.5
    # sill = 2.0 + 1.5 = 3.5
    assert model.sill == pytest.approx(3.5)


def test_nugget_in_variogram_with_nugget():
    model = Exp(var=2.0, len_scale=4.0, nugget=0.5, rescale=1.0)
    r = np.array([0.0, 4.0])
    # r=0: 0
    # r=4: nugget + var*(1 - exp(-4/4)) = 0.5 + 2*(1 - exp(-1))
    expected = [0.0, 0.5 + 2.0 * (1.0 - np.exp(-1.0))]
    np.testing.assert_allclose(model.vario_nugget(r), expected, atol=1e-12)


def test_nugget_in_covariance_with_nugget():
    model = Exp(var=2.0, len_scale=4.0, nugget=0.5, rescale=1.0)
    r = np.array([0.0, 4.0])
    # r=0: var + nugget = 2.0 + 0.5 = 2.5
    # r=4: var*exp(-4/4) = 2*exp(-1), no nugget away from the origin
    expected = [2.5, 2.0 * np.exp(-1.0)]
    np.testing.assert_allclose(model.cov_nugget(r), expected, rtol=1e-12)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.
# LOOKS WRONG: `temporal=True` is said to "increase `dim` and `field_dim` by 1", but `dim` is said to already include the temporal dimension, so I would expect only a `spatial_dim` input to be increased by 1.
