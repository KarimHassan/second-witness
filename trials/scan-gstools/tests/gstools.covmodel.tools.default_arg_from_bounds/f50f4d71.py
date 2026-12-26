import numpy as np
import pytest

from gstools.covmodel.tools import default_arg_from_bounds


# The documentation gives no formula for the default value.
# It only states that a float is returned and that it lies in the given bounds.
FINITE_BOUNDS = [
    [0.0, 1.0],  # expected: 0.0 <= value <= 1.0
    [0.0, 10.0],  # expected: 0.0 <= value <= 10.0
    [2.0, 5.0],  # expected: 2.0 <= value <= 5.0
    [-5.0, -2.0],  # expected: -5.0 <= value <= -2.0
    [-3.0, 7.0],  # expected: -3.0 <= value <= 7.0
    [100.0, 101.0],  # expected: 100.0 <= value <= 101.0
    [1e-8, 2e-8],  # expected: 1e-8 <= value <= 2e-8
    [1e6, 2e6],  # expected: 1000000.0 <= value <= 2000000.0
]


@pytest.mark.parametrize("bounds", FINITE_BOUNDS)
def test_default_lies_within_finite_bounds(bounds):
    low, high = bounds
    value = default_arg_from_bounds(list(bounds))
    assert low <= value <= high


@pytest.mark.parametrize("bounds", FINITE_BOUNDS)
def test_default_is_float(bounds):
    value = default_arg_from_bounds(list(bounds))
    assert isinstance(value, float)


def test_integer_bounds_give_float_within_bounds():
    value = default_arg_from_bounds([1, 4])
    # documented return type: float; expected: 1 <= value <= 4
    assert isinstance(value, float)
    assert 1 <= value <= 4


@pytest.mark.parametrize(
    "bounds",
    [
        [0.0, np.inf],  # expected: 0.0 <= value <= inf
        [5.0, np.inf],  # expected: 5.0 <= value <= inf
        [-np.inf, 0.0],  # expected: -inf <= value <= 0.0
        [-np.inf, -5.0],  # expected: -inf <= value <= -5.0
        [-np.inf, np.inf],  # expected: any float that is not NaN
    ],
)
def test_default_lies_within_unbounded_ranges(bounds):
    low, high = bounds
    value = default_arg_from_bounds(list(bounds))
    assert isinstance(value, float)
    assert low <= value <= high


def test_input_bounds_are_not_needed_to_change_between_calls():
    first = default_arg_from_bounds([2.0, 5.0])
    second = default_arg_from_bounds([20.0, 50.0])
    # expected: 2.0 <= first <= 5.0 and 20.0 <= second <= 50.0
    assert 2.0 <= first <= 5.0
    assert 20.0 <= second <= 50.0


# NOT SETTLED: the documentation does not say which value inside the bounds is the default (e.g. midpoint or an offset from one end, especially when one side is unbounded), so what rule should determine it?
# NOT SETTLED: the documentation does not say whether the bounds are open or closed or how a list states this, so may the default equal an endpoint?
