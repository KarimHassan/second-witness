import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


class Exp(CovModel):
    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float))


MODELS = [Gau, Exp]


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("nugget", [1e-6, 0.1, 1.0, 25.0])
def test_roughness_is_zero_with_nugget(cls, nugget):
    model = cls(dim=2, var=2.0, len_scale=3.0, nugget=nugget)
    # expected 0: documented as "Zero for any present nugget"
    assert model.roughness == 0


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_roughness_is_zero_with_nugget_in_each_dim(dim):
    model = Exp(dim=dim, nugget=0.5)
    # expected 0: nugget 0.5 is present, independent of dimension
    assert model.roughness == 0


def test_roughness_is_zero_with_nugget_and_anisotropy_and_rotation():
    model = Gau(dim=3, len_scale=[4.0, 2.0, 1.0], angles=[0.3, 0.2, 0.1], nugget=0.5)
    # expected 0: nugget 0.5 is present
    assert model.roughness == 0


def test_roughness_is_zero_after_nugget_is_added():
    model = Gau(dim=2)
    model.roughness  # evaluate once without a nugget first
    model.nugget = 0.2
    # expected 0: the model now has a nugget of 0.2
    assert model.roughness == 0


@pytest.mark.parametrize("cls", MODELS)
def test_roughness_without_nugget_is_finite_float(cls):
    result = cls(dim=2, var=2.0, len_scale=3.0).roughness
    # documented type is float; no value is asserted as no formula is given
    assert isinstance(result, float)
    assert np.isfinite(result)


@pytest.mark.parametrize("cls", MODELS)
def test_calc_roughness_returns_finite_scalar(cls):
    result = cls(dim=2, var=2.0, len_scale=3.0).calc_roughness()
    assert np.ndim(result) == 0
    assert np.isfinite(result)


@pytest.mark.parametrize("cls", MODELS)
def test_calc_roughness_default_arguments(cls):
    model = cls(dim=2, len_scale=3.0)
    # signature defaults: x = 0.0001, dx = 0.0001
    expected = model.calc_roughness(x=1e-4, dx=1e-4)
    assert model.calc_roughness() == pytest.approx(expected)


@pytest.mark.parametrize("cls", MODELS)
def test_calc_roughness_is_repeatable_and_does_not_change_model(cls):
    model = cls(dim=3, var=2.0, len_scale=3.0, anis=[0.5, 0.25])
    first = model.calc_roughness()
    second = model.calc_roughness()
    # same model and same arguments must give the same result
    assert second == pytest.approx(first)
    # a calculation must leave the parameters as constructed
    assert model.var == pytest.approx(2.0)
    assert model.len_scale == pytest.approx(3.0)
    assert model.nugget == 0.0
    assert np.allclose(model.anis, [0.5, 0.25])


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: No formula or definition of roughness is given, nor the roles of `x` and `dx`; which quantity, limit and finite-difference scheme should `calc_roughness` compute?
# NOT SETTLED: "Zero for any present nugget" is stated only for the `roughness` property; should `calc_roughness` also return zero when the model has a nugget?
