import numpy as np
import pytest

from scores.pandas.continuous import rmse

# pytest.importorskip is deliberately not used: a failed import should fail the run.
# pandas is used only to build the Series inputs that this function requires.
import pandas as pd


def test_documented_example():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # errors 0.3, -0.1, -0.1; squares 0.09 + 0.01 + 0.01 = 0.11; sqrt(0.11 / 3)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(0.11 / 3))


def test_mixed_sign_errors_do_not_cancel():
    fcst = pd.Series([11.0, 8.0, 13.0, 6.0])
    obs = pd.Series([10.0, 10.0, 10.0, 10.0])
    # errors 1, -2, 3, -4; squares 1 + 4 + 9 + 16 = 30; sqrt(30 / 4) = sqrt(7.5)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(7.5))


def test_result_is_root_of_mean_square_not_mean_absolute_error():
    fcst = pd.Series([0.0, 0.0, 0.0, 10.0])
    obs = pd.Series([0.0, 0.0, 0.0, 0.0])
    # squares 0 + 0 + 0 + 100 = 100; sqrt(100 / 4) = 5 (mean absolute error would be 2.5)
    assert rmse(fcst, obs) == pytest.approx(5.0)


def test_perfect_forecast():
    data = pd.Series([-3.5, 0.0, 2.25, 100.0])
    # all errors are 0; sqrt(0 / 4) = 0
    assert rmse(data, data.copy()) == pytest.approx(0.0)


def test_single_pair():
    # sqrt((2 - 5)^2 / 1) = 3
    assert rmse(pd.Series([2.0]), pd.Series([5.0])) == pytest.approx(3.0)


def test_negative_values():
    fcst = pd.Series([-5.0, -1.0])
    obs = pd.Series([-2.0, 3.0])
    # errors -3, -4; squares 9 + 16 = 25; sqrt(25 / 2) = sqrt(12.5)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(12.5))


def test_integer_input_is_not_truncated():
    fcst = pd.Series([1, 2])
    obs = pd.Series([0, 0])
    # squares 1 + 4 = 5; sqrt(5 / 2) = sqrt(2.5)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(2.5))


def test_swapping_forecast_and_observation_gives_same_value():
    fcst = pd.Series([1.0, 4.0, 9.0])
    obs = pd.Series([2.0, 2.0, 2.0])
    # squares 1 + 4 + 49 = 54; sqrt(54 / 3) = sqrt(18)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(18.0))
    assert rmse(obs, fcst) == pytest.approx(np.sqrt(18.0))


def test_result_is_a_single_number():
    result = rmse(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 5.0]))
    assert np.ndim(result) == 0
    # squares 0 + 0 + 4 = 4; sqrt(4 / 3)
    assert result == pytest.approx(np.sqrt(4.0 / 3.0))


def test_angular_uses_shortest_difference():
    fcst = pd.Series([350.0, 10.0, 90.0, 180.0])
    obs = pd.Series([10.0, 350.0, 60.0, 170.0])
    # circular differences 20, 20, 30, 10
    # squares 400 + 400 + 900 + 100 = 1800; sqrt(1800 / 4) = sqrt(450)
    assert rmse(fcst, obs, is_angular=True) == pytest.approx(np.sqrt(450.0))


def test_default_is_not_angular():
    fcst = pd.Series([350.0, 10.0, 90.0, 180.0])
    obs = pd.Series([10.0, 350.0, 60.0, 170.0])
    # linear differences 340, -340, 30, 10
    # squares 115600 + 115600 + 900 + 100 = 232200; sqrt(232200 / 4) = sqrt(58050)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(58050.0))


def test_angular_across_north():
    fcst = pd.Series([0.0, 359.0])
    obs = pd.Series([359.0, 0.0])
    # circular differences 1, 1; sqrt((1 + 1) / 2) = 1
    assert rmse(fcst, obs, is_angular=True) == pytest.approx(1.0)


def test_angular_difference_greater_than_180():
    # |270 - 45| = 225; circular difference 360 - 225 = 135; sqrt(135^2 / 1) = 135
    assert rmse(pd.Series([270.0]), pd.Series([45.0]), is_angular=True) == pytest.approx(135.0)


# LOOKS WRONG: the Returns section states a pandas.Series containing one number, but the example returns np.float64; I would expect the return type to be documented as a float scalar, since all dimensions are reduced.

# NOT SETTLED: missing values (NaN) in fcst or obs could be skipped or could make the result NaN; which is intended?
# NOT SETTLED: Series with the same length but differently ordered or partly different indexes could be paired by label or by position; which is intended, and what happens to unmatched labels?
