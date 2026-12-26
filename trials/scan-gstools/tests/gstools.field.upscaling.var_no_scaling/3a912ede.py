import numpy as np
import pytest

import gstools as gs
from gstools.field.upscaling import var_no_scaling


@pytest.mark.parametrize("model_class", [gs.Gaussian, gs.Exponential, gs.Spherical])
def test_returns_model_variance_for_different_models(model_class):
    model = model_class(dim=2, var=2.5, len_scale=10.0)
    # bypassing scaling: result = model variance = 2.5
    assert var_no_scaling(model) == pytest.approx(2.5)


@pytest.mark.parametrize("variance", [1e-6, 0.5, 1.0, 37.0, 1e6])
def test_returns_variance_across_magnitudes(variance):
    model = gs.Gaussian(dim=3, var=variance, len_scale=4.0)
    # no scaling: result = input variance
    assert var_no_scaling(model) == pytest.approx(variance, rel=1e-12, abs=0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_variance_independent_of_dimension(dim):
    model = gs.Exponential(dim=dim, var=1.7, len_scale=3.0)
    # no scaling in any dimension: result = 1.7
    assert var_no_scaling(model) == pytest.approx(1.7)


@pytest.mark.parametrize("len_scale", [0.01, 1.0, 1000.0])
def test_variance_independent_of_length_scale(len_scale):
    model = gs.Gaussian(dim=2, var=3.0, len_scale=len_scale)
    # length scale does not enter: result = 3.0
    assert var_no_scaling(model) == pytest.approx(3.0)


def test_nugget_is_not_added_to_variance():
    model = gs.Gaussian(dim=2, var=2.0, len_scale=5.0, nugget=0.75)
    # model variance = 2.0 (the sill, 2.0 + 0.75 = 2.75, is a different quantity)
    assert var_no_scaling(model) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((10.0,), {}),
        ((np.array([0.1, 1.0, 100.0]),), {}),
        ((1.0, 2.0, 3.0), {}),
        ((), {"point_volumes": 50.0}),
        ((np.array([1.0, 8.0]),), {"extra": "ignored"}),
    ],
)
def test_extra_arguments_do_not_scale_variance(args, kwargs):
    model = gs.Spherical(dim=3, var=4.2, len_scale=2.0)
    result = var_no_scaling(model, *args, **kwargs)
    # scaling is bypassed, so extra arguments have no effect: result = 4.2
    assert np.ndim(result) == 0
    assert result == pytest.approx(4.2)


def test_reflects_updated_model_variance():
    model = gs.Gaussian(dim=2, var=1.0, len_scale=2.0)
    model.var = 6.5
    # current model variance after reassignment = 6.5
    assert var_no_scaling(model) == pytest.approx(6.5)


def test_does_not_modify_model():
    model = gs.Gaussian(dim=2, var=2.0, len_scale=5.0, nugget=0.5)
    var_no_scaling(model, np.array([1.0, 10.0]))
    # parameters stay as constructed: var = 2.0, len_scale = 5.0, nugget = 0.5
    assert model.var == pytest.approx(2.0)
    assert model.len_scale == pytest.approx(5.0)
    assert model.nugget == pytest.approx(0.5)
