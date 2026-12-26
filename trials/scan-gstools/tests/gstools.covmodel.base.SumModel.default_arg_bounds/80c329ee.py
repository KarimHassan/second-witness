import numpy as np
import pytest

import gstools as gs
from gstools.covmodel.base import SumModel


def make_model():
    first = gs.Gaussian(dim=3, var=1.0, len_scale=2.0)
    second = gs.Exponential(dim=3, var=3.0, len_scale=6.0)
    return SumModel(first, second, nugget=0.5)


def test_returns_dict():
    assert isinstance(make_model().default_arg_bounds(), dict)


def test_has_bounds_for_main_scalar_arguments():
    bounds = make_model().default_arg_bounds()
    # the class exposes var, len_scale and nugget as bounded arguments
    assert {"var", "len_scale", "nugget"} <= set(bounds)


def test_keys_are_arguments_of_the_model():
    model = make_model()
    # anis is a documented argument even if listed differently in model.arg
    assert set(model.default_arg_bounds()) <= set(model.arg) | {"anis"}


def test_each_lower_bound_is_below_upper_bound():
    for value in make_model().default_arg_bounds().values():
        assert value[0] < value[1]


@pytest.mark.parametrize("name", ["var", "len_scale", "nugget", "anis"])
def test_lower_bound_is_not_negative(name):
    bounds = make_model().default_arg_bounds()
    if name == "anis" and name not in bounds:
        pytest.skip("no default bounds given for anis")
    # variances, lengths and length ratios cannot be negative, so lower >= 0
    assert bounds[name][0] >= 0.0


def test_nugget_bounds_admit_default_nugget():
    bounds = make_model().default_arg_bounds()
    # default nugget is 0.0 and a nugget cannot be negative, so lower = 0
    assert bounds["nugget"][0] == 0.0


def test_total_variance_lies_within_bounds():
    bounds = make_model().default_arg_bounds()
    # var = 1 + 3 = 4
    assert bounds["var"][0] <= 4.0 <= bounds["var"][1]


def test_total_len_scale_lies_within_bounds():
    bounds = make_model().default_arg_bounds()
    # len_scale = (1 * 2 + 3 * 6) / (1 + 3) = 5
    assert bounds["len_scale"][0] <= 5.0 <= bounds["len_scale"][1]


def test_given_nugget_lies_within_bounds():
    bounds = make_model().default_arg_bounds()
    # nugget = 0.5 as passed to the constructor
    assert bounds["nugget"][0] <= 0.5 <= bounds["nugget"][1]


@pytest.mark.parametrize("name", ["var", "len_scale", "nugget"])
def test_fresh_model_uses_default_bounds(name):
    model = make_model()
    default = model.default_arg_bounds()[name]
    current = getattr(model, name + "_bounds")
    # no bounds were changed, so the bounds in force are the defaults
    assert np.allclose(current[:2], default[:2])


@pytest.mark.parametrize("name", ["var", "len_scale", "nugget"])
def test_arg_bounds_contains_defaults_on_fresh_model(name):
    model = make_model()
    default = model.default_arg_bounds()[name]
    assert np.allclose(model.arg_bounds[name][:2], default[:2])


def test_defaults_do_not_change_when_bounds_are_set():
    model = make_model()
    before = model.default_arg_bounds()
    # current var = 4 lies inside [0.5, 10]
    model.set_arg_bounds(var=[0.5, 10.0])
    after = model.default_arg_bounds()
    assert set(after) == set(before)
    assert np.allclose(after["var"][:2], before["var"][:2])


# LOOKS WRONG: the sum model's len_scale is called the "variance-weighted sum" of sub length scales, I would expect the variance-weighted mean (weights var_i / var), since an unnormalized sum has units of variance times length.
# LOOKS WRONG: the opt_arg text names "length_scale_<i>" and "length_scales", I would expect "len_scale_<i>" and "len_scales", which is how the parameter is documented.
# LOOKS WRONG: anis is said to be ignored if multiple "len_scales" are given, I would expect multiple values of "len_scale", since "len_scales" holds one length per sub model rather than per direction.

# NOT SETTLED: the default bounds are not stated, so which keys must the dictionary contain, what are their limits, and are the endpoints included?
