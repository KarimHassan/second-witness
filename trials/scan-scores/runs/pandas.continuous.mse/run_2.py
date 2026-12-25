import numpy as np
import pandas as pd
import pytest

from scores.pandas.continuous import mse


def test_documented_example_values():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # (0.3^2 + (-0.1)^2 + (-0.1)^2) / 3 = (0.09 + 0.01 + 0.01) / 3 = 0.11 / 3
    assert mse(fcst, obs) == pytest.approx(0.11 / 3)


def test_perfect_forecast_is_zero():
    data = pd.Series([-3.0, 0.0, 2.5, 100.0])
    # every difference is 0, so the mean of squares is 0
    assert mse(data, data.copy()) == pytest.approx(0.0)


def test_mixed_sign_errors_do_not_cancel():
    fcst = pd.Series([2.0, -2.0])
    obs = pd.Series([0.0, 0.0])
    # (2^2 + (-2)^2) / 2 = (4 + 4) / 2 = 4
    assert mse(fcst, obs) == pytest.approx(4.0)


def test_unequal_errors_are_squared_before_averaging():
    fcst = pd.Series([1, 2, 3, 10])
    obs = pd.Series([1, 1, 1, 1])
    # (0 + 1 + 4 + 81) / 4 = 86 / 4 = 21.5
    assert mse(fcst, obs) == pytest.approx(21.5)


def test_single_element():
    # (5 - 8)^2 / 1 = 9
    assert mse(pd.Series([5.0]), pd.Series([8.0])) == pytest.approx(9.0)


def test_symmetric_in_arguments():
    fcst = pd.Series([1.0, 4.0, -2.0])
    obs = pd.Series([3.0, 1.0, -1.0])
    # ((-2)^2 + 3^2 + (-1)^2) / 3 = 14 / 3
    assert mse(fcst, obs) == pytest.approx(14 / 3)
    assert mse(obs, fcst) == pytest.approx(14 / 3)


def test_returns_single_value():
    result = mse(pd.Series([1.0, 2.0]), pd.Series([2.0, 4.0]))
    assert np.size(result) == 1
    # (1 + 4) / 2 = 2.5
    assert np.asarray(result).item() == pytest.approx(2.5)


def test_string_index_shared_by_both_series():
    fcst = pd.Series([3.0, 5.0], index=["a", "b"])
    obs = pd.Series([1.0, 2.0], index=["a", "b"])
    # (2^2 + 3^2) / 2 = 13 / 2 = 6.5
    assert mse(fcst, obs) == pytest.approx(6.5)


def test_default_is_not_angular():
    fcst = pd.Series([350.0])
    obs = pd.Series([10.0])
    # 340^2 = 115600
    assert mse(fcst, obs) == pytest.approx(115600.0)


def test_angular_wraps_across_north():
    fcst = pd.Series([350.0, 10.0])
    obs = pd.Series([10.0, 350.0])
    # shortest separation is 20 degrees in both cases: (400 + 400) / 2 = 400
    assert mse(fcst, obs, is_angular=True) == pytest.approx(400.0)


def test_angular_matches_linear_for_small_differences():
    fcst = pd.Series([100.0, 200.0])
    obs = pd.Series([90.0, 230.0])
    # (10^2 + (-30)^2) / 2 = (100 + 900) / 2 = 500
    assert mse(fcst, obs, is_angular=True) == pytest.approx(500.0)


def test_angular_difference_larger_than_half_circle():
    fcst = pd.Series([0.0, 300.0])
    obs = pd.Series([270.0, 45.0])
    # shortest separations are 90 and 105: (8100 + 11025) / 2 = 9562.5
    assert mse(fcst, obs, is_angular=True) == pytest.approx(9562.5)


def test_angular_zero_and_360_are_the_same_direction():
    fcst = pd.Series([0.0, 360.0])
    obs = pd.Series([360.0, 0.0])
    # separation is 0 degrees in both cases
    assert mse(fcst, obs, is_angular=True) == pytest.approx(0.0)


# LOOKS WRONG: the Returns section says a pandas.Series is returned (annotation PandasType), but the example shows np.float64; I would expect the documented type to be a scalar float, since all dimensions are reduced.

# NOT SETTLED: missing values are not addressed; should a NaN in either series be dropped from the mean, or should it make the result NaN?
# NOT SETTLED: pairing of series with different index order or labels is not stated; should values be matched by index label or by position?
