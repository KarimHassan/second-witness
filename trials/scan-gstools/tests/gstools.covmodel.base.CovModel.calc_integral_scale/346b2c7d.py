import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(h))


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-np.asarray(h) ** 2)


MODELS = [Exp, Gau]


@pytest.mark.parametrize("model_cls", MODELS)
def test_returns_finite_positive_scalar(model_cls):
    result = model_cls(dim=2, len_scale=2.0).calc_integral_scale()
    assert np.ndim(result) == 0
    assert np.isfinite(result)
    assert result > 0


@pytest.mark.parametrize("model_cls", MODELS)
def test_agrees_with_integral_scale_property(model_cls):
    model = model_cls(dim=3, len_scale=2.5)
    # the property and the calculation describe the same main integral scale
    assert model.calc_integral_scale() == pytest.approx(
        model.integral_scale, rel=1e-6
    )


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("target", [0.5, 3.0, 20.0])
def test_matches_integral_scale_given_to_constructor(model_cls, target):
    # len_scale is ignored and recalculated so the integral scale equals target
    model = model_cls(dim=2, len_scale=7.0, integral_scale=target)
    # expected = target
    assert model.calc_integral_scale() == pytest.approx(target, rel=1e-4)


@pytest.mark.parametrize("model_cls", MODELS)
def test_matches_main_value_of_integral_scale_list(model_cls):
    model = model_cls(dim=2, integral_scale=[4.0, 2.0])
    # main direction is the first entry: expected = 4.0
    assert model.calc_integral_scale() == pytest.approx(4.0, rel=1e-4)


@pytest.mark.parametrize("model_cls", MODELS)
def test_ignores_anisotropy_and_rotation(model_cls):
    iso = model_cls(dim=3, len_scale=2.0)
    aniso = model_cls(
        dim=3, len_scale=2.0, anis=[0.3, 0.1], angles=[0.4, 0.2, 0.1]
    )
    # both have the same isotropic model (main len_scale = 2.0)
    assert aniso.calc_integral_scale() == pytest.approx(
        iso.calc_integral_scale(), rel=1e-6
    )


@pytest.mark.parametrize("model_cls", MODELS)
def test_rescale_divides_length_scale(model_cls):
    rescaled = model_cls(dim=2, len_scale=6.0, rescale=3.0)
    # 6.0 / 3.0 = 2.0
    plain = model_cls(dim=2, len_scale=2.0, rescale=1.0)
    assert rescaled.calc_integral_scale() == pytest.approx(
        plain.calc_integral_scale(), rel=1e-6
    )


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("len_scale", [0.5, 1.0, 5.0])
def test_rescale_can_make_len_scale_coincide_with_integral_scale(
    model_cls, len_scale
):
    unit = model_cls(dim=2, len_scale=1.0, rescale=1.0).calc_integral_scale()
    model = model_cls(dim=2, len_scale=len_scale, rescale=unit)
    # (len_scale / unit) * unit = len_scale
    assert model.calc_integral_scale() == pytest.approx(len_scale, rel=1e-5)


@pytest.mark.parametrize("model_cls", MODELS)
def test_calculation_leaves_model_unchanged(model_cls):
    model = model_cls(dim=2, len_scale=3.0, var=2.0, nugget=0.5)
    first = model.calc_integral_scale()
    second = model.calc_integral_scale()
    assert second == pytest.approx(first, rel=1e-12)
    # constructor values: len_scale = 3.0, var = 2.0, nugget = 0.5
    assert model.len_scale == pytest.approx(3.0)
    assert model.var == pytest.approx(2.0)
    assert model.nugget == pytest.approx(0.5)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already describes the nugget bounds.

# NOT SETTLED: No formula is given for the integral scale; is it the integral of the isotropic correlation from 0 to infinity, or something else (for example dimension-dependent)?
