import numpy as np
import pytest

from gstools import Exponential, Gaussian, Matern
from gstools.covmodel.base import SumModel


def make_sum(**kwargs):
    # total var = 1 + 3 = 4
    # len_scale = (1 * 2 + 3 * 6) / 4 = 5
    return SumModel(
        Gaussian(var=1.0, len_scale=2.0),
        Exponential(var=3.0, len_scale=6.0),
        **kwargs,
    )


def test_rescale_is_one_for_two_models():
    # documented constant: 1
    assert make_sum().rescale == 1.0


def test_rescale_is_scalar():
    rescale = make_sum().rescale
    assert np.isscalar(rescale)
    # documented constant: 1
    assert float(rescale) == 1.0


def test_rescale_is_one_for_empty_sum():
    # pure nugget model, documented constant: 1
    assert SumModel(nugget=2.0).rescale == 1.0


@pytest.mark.parametrize("cls", [Gaussian, Exponential, Matern])
def test_rescale_is_one_for_single_model(cls):
    # documented constant: 1, whatever the sub-model type
    assert SumModel(cls(var=2.0, len_scale=3.0)).rescale == 1.0


@pytest.mark.parametrize("cls", [Gaussian, Exponential, Matern])
def test_rescale_ignores_sub_model_rescale(cls):
    model = SumModel(cls(rescale=7.0), cls(rescale=0.25))
    # documented constant: 1, not 7, 0.25 or a mean of them
    assert model.rescale == 1.0


def test_rescale_is_one_for_model_classes():
    # classes instead of instances are allowed, constant: 1
    assert SumModel(Gaussian, Exponential).rescale == 1.0


def test_len_rescaled_equals_len_scale():
    model = make_sum()
    # (1 * 2 + 3 * 6) / (1 + 3) = 20 / 4 = 5
    assert model.len_scale == pytest.approx(5.0)
    # a rescale factor of 1 leaves 5 unchanged
    assert model.len_rescaled == pytest.approx(5.0)


def test_rescale_stays_one_after_total_len_scale_reset():
    model = make_sum()
    model.len_scale = 10.0
    # documented constant: 1
    assert model.rescale == 1.0
    # new total length scale 10, divided or multiplied by 1 = 10
    assert model.len_rescaled == pytest.approx(10.0)


def test_rescale_stays_one_after_total_var_reset():
    model = make_sum()
    model.var = 8.0
    # documented constant: 1
    assert model.rescale == 1.0
    # both vars are doubled, so weights stay 1/4 and 3/4: len_scale = 5
    assert model.len_rescaled == pytest.approx(5.0)


def test_rescale_is_one_with_vars_and_len_scales():
    model = make_sum(vars=[2.0, 2.0], len_scales=[4.0, 8.0])
    # documented constant: 1
    assert model.rescale == 1.0
    # (2 * 4 + 2 * 8) / (2 + 2) = 24 / 4 = 6
    assert model.len_rescaled == pytest.approx(6.0)


def test_rescale_is_one_with_integral_scale():
    model = make_sum(integral_scale=4.0)
    # documented constant: 1
    assert model.rescale == 1.0
    # the requested integral scale must be matched
    assert model.integral_scale == pytest.approx(4.0)


def test_rescale_is_one_for_latlon_model():
    model = SumModel(
        Gaussian(latlon=True, geo_scale=6371.0, len_scale=500.0),
        Exponential(latlon=True, geo_scale=6371.0, len_scale=500.0),
    )
    # documented constant: 1, independent of geo_scale
    assert model.rescale == 1.0


def test_rescale_is_one_for_temporal_model():
    model = SumModel(
        Gaussian(temporal=True, spatial_dim=2),
        Exponential(temporal=True, spatial_dim=2),
    )
    # documented constant: 1
    assert model.rescale == 1.0


# LOOKS WRONG: `**opt_arg` names `length_scale_<i>` and `length_scales`, I would expect `len_scale_<i>` and `len_scales`, since the documented parameter and property are `len_scales`.
# LOOKS WRONG: latlon says `dim` will be set to `3`, I would expect 4 when temporal is true, since temporal is said to increase `dim` by 1.
# LOOKS WRONG: `anis` is said to be ignored if multiple `len_scales` are given, I would expect multiple `len_scale` values, since `len_scales` holds one length per sub-model and not per direction.
# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.
