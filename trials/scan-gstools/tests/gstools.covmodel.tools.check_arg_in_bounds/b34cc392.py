import numpy as np
import pytest

from gstools import Gaussian
from gstools.covmodel.tools import check_arg_in_bounds

# The documentation does not say how the result is encoded (bool, code, ...).
# These tests only require that in-bounds values share one result and that
# out-of-bounds values give a different one.


def make_model(arg="var", bounds=(1.0, 5.0)):
    """Gaussian model with current value 2.0 and explicit closed bounds."""
    model = Gaussian(dim=2, **{arg: 2.0})
    model.set_arg_bounds(**{arg: [bounds[0], bounds[1], "cc"]})
    return model


@pytest.mark.parametrize("arg", ["var", "len_scale", "nugget"])
def test_in_bounds_values_give_same_result(arg):
    model = make_model(arg)
    # 1 < 1.5 < 5, 1 < 3 < 5, 1 < 4.5 < 5: all inside
    results = [check_arg_in_bounds(model, arg, val) for val in (1.5, 3.0, 4.5)]
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("arg", ["var", "len_scale", "nugget"])
@pytest.mark.parametrize("val", [0.5, 7.0])
def test_out_of_bounds_differs_from_in_bounds(arg, val):
    model = make_model(arg)
    inside = check_arg_in_bounds(model, arg, 3.0)  # 1 < 3 < 5
    outside = check_arg_in_bounds(model, arg, val)  # 0.5 < 1, 7 > 5
    assert outside != inside


def test_bounds_are_taken_from_given_model():
    narrow = make_model(bounds=(1.0, 5.0))
    wide = make_model(bounds=(1.0, 10.0))
    inside = check_arg_in_bounds(narrow, "var", 3.0)  # 1 < 3 < 5
    # 1 < 7 < 10: inside for the wide model
    assert check_arg_in_bounds(wide, "var", 7.0) == inside
    # 7 > 5: outside for the narrow model
    assert check_arg_in_bounds(narrow, "var", 7.0) != inside


def test_omitted_value_uses_valid_model_value():
    model = make_model()
    # the model's current var is 2.0, and 1 < 2 < 5
    assert check_arg_in_bounds(model, "var") == check_arg_in_bounds(
        model, "var", 2.0
    )


def test_numpy_scalar_matches_float():
    model = make_model()
    # np.float64(3.0) is the same value as 3.0
    assert check_arg_in_bounds(model, "var", np.float64(3.0)) == (
        check_arg_in_bounds(model, "var", 3.0)
    )


def test_error_flag_does_not_raise_for_in_bounds_value():
    model = make_model()
    expected = check_arg_in_bounds(model, "var", 3.0)  # 1 < 3 < 5
    assert check_arg_in_bounds(model, "var", 3.0, error=True) == expected


# NOT SETTLED: the return value is not described, so what exactly is returned for in-bounds, too-low and too-high values (bool or status code)?
# NOT SETTLED: the `error` argument is not described, so should `error=True` raise for an out-of-bounds value, and what does `error=False` do instead?
