import numpy as np
import pandas as pd
import pytest

from scores.pandas.continuous import mse


def _value(result):
    """Extract the single number, whether it is a scalar or a length-one object."""
    return float(np.asarray(result).item())


def test_documented_example():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # (0.3^2 + (-0.1)^2 + (-0.1)^2) / 3 = (0.09 + 0.01 + 0.01) / 3 = 0.11 / 3
    assert _value(mse(fcst, obs)) == pytest.approx(0.11 / 3)


def test_mixed_sign_errors_are_squared_before_averaging():
    fcst = pd.Series([1.0, 2.0, 3.0, 4.0])
    obs = pd.Series([2.0, 2.0, 1.0, 8.0])
    # ((-1)^2 + 0^2 + 2^2 + (-4)^2) / 4 = (1 + 0 + 4 + 16) / 4 = 5.25
    assert _value(mse(fcst, obs)) == pytest.approx(5.25)


def test_negative_values():
    fcst = pd.Series([-3.0, -1.0])
    obs = pd.Series([2.0, -5.0])
    # ((-5)^2 + 4^2) / 2 = (25 + 16) / 2 = 20.5
    assert _value(mse(fcst, obs)) == pytest.approx(20.5)


def test_integer_input_gives_fractional_mean():
    fcst = pd.Series([1, 2])
    obs = pd.Series([0, 0])
    # (1^2 + 2^2) / 2 = 5 / 2 = 2.5
    assert _value(mse(fcst, obs)) == pytest.approx(2.5)


def test_perfect_forecast_is_zero():
    data = pd.Series([3.2, -1.0, 7.5])
    # (0^2 + 0^2 + 0^2) / 3 = 0
    assert _value(mse(data, data.copy())) == pytest.approx(0.0)


def test_single_pair():
    # (7 - 4)^2 / 1 = 9
    assert _value(mse(pd.Series([7.0]), pd.Series([4.0]))) == pytest.approx(9.0)


def test_swapping_forecast_and_observation_gives_same_result():
    first = pd.Series([1.0, 5.0])
    second = pd.Series([4.0, 1.0])
    # (3^2 + 4^2) / 2 = (9 + 16) / 2 = 12.5
    assert _value(mse(first, second)) == pytest.approx(12.5)
    assert _value(mse(second, first)) == pytest.approx(12.5)


def test_default_is_not_angular():
    fcst = pd.Series([350.0])
    obs = pd.Series([10.0])
    # (350 - 10)^2 = 340^2 = 115600
    assert _value(mse(fcst, obs)) == pytest.approx(115600.0)


def test_angular_wraps_across_north_in_both_directions():
    fcst = pd.Series([350.0, 10.0, 90.0])
    obs = pd.Series([10.0, 350.0, 100.0])
    # circular differences 20, 20, 10: (400 + 400 + 100) / 3 = 300
    assert _value(mse(fcst, obs, is_angular=True)) == pytest.approx(300.0)


def test_angular_opposite_and_right_angle():
    fcst = pd.Series([0.0, 270.0])
    obs = pd.Series([180.0, 0.0])
    # circular differences 180, 90: (32400 + 8100) / 2 = 20250
    assert _value(mse(fcst, obs, is_angular=True)) == pytest.approx(20250.0)


def test_angular_matches_linear_for_small_differences():
    fcst = pd.Series([30.0, 100.0])
    obs = pd.Series([40.0, 70.0])
    # differences 10, 30 (both under 180): (100 + 900) / 2 = 500
    assert _value(mse(fcst, obs, is_angular=True)) == pytest.approx(500.0)


# LOOKS WRONG: the Returns section says a pandas.Series containing one number, but the example shows np.float64; I would expect the documented return type to be a float scalar, since all dimensions are reduced.

# NOT SETTLED: missing values are not addressed; should a NaN in either series be dropped from the mean (and from n), or should the result be NaN?
# NOT SETTLED: pairing of series with differently ordered or partly overlapping indexes is not stated; should values be matched by index label or by position, and what happens to unmatched labels?
