import numpy as np
import pandas as pd
import pytest

from scores.pandas.continuous import mse


def _value(result):
    # Accept a scalar or a one-element Series, but require exactly one number.
    values = np.asarray(result, dtype=float).reshape(-1)
    assert values.size == 1
    return values[0]


def test_documented_example():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # (0.3^2 + (-0.1)^2 + (-0.1)^2) / 3 = (0.09 + 0.01 + 0.01) / 3 = 0.11 / 3
    assert _value(mse(fcst, obs)) == pytest.approx(0.11 / 3)


def test_perfect_forecast_is_zero():
    data = pd.Series([-3.0, 0.0, 2.5, 100.0])
    # every difference is 0, so the mean of the squares is 0
    assert _value(mse(data, data.copy())) == pytest.approx(0.0)


def test_mixed_sign_errors_do_not_cancel():
    fcst = pd.Series([3.0, -3.0])
    obs = pd.Series([0.0, 0.0])
    # (3^2 + (-3)^2) / 2 = (9 + 9) / 2 = 9
    assert _value(mse(fcst, obs)) == pytest.approx(9.0)


def test_unequal_errors_are_squared_before_averaging():
    fcst = pd.Series([1.0, 2.0, 3.0, 14.0])
    obs = pd.Series([1.0, 1.0, 1.0, 4.0])
    # (0^2 + 1^2 + 2^2 + 10^2) / 4 = 105 / 4 = 26.25
    assert _value(mse(fcst, obs)) == pytest.approx(26.25)


def test_single_element():
    # (2 - 7)^2 / 1 = 25
    assert _value(mse(pd.Series([2.0]), pd.Series([7.0]))) == pytest.approx(25.0)


def test_integer_input():
    fcst = pd.Series([1, 2])
    obs = pd.Series([2, 4])
    # ((-1)^2 + (-2)^2) / 2 = 5 / 2 = 2.5
    assert _value(mse(fcst, obs)) == pytest.approx(2.5)


def test_symmetric_in_fcst_and_obs():
    fcst = pd.Series([4.0, -1.0, 2.0])
    obs = pd.Series([1.0, 1.0, 2.0])
    # (3^2 + (-2)^2 + 0^2) / 3 = 13 / 3
    assert _value(mse(fcst, obs)) == pytest.approx(13 / 3)
    assert _value(mse(obs, fcst)) == pytest.approx(13 / 3)


def test_non_default_index_shared_by_both():
    index = ["a", "b", "c"]
    fcst = pd.Series([2.0, 4.0, 6.0], index=index)
    obs = pd.Series([1.0, 2.0, 3.0], index=index)
    # (1^2 + 2^2 + 3^2) / 3 = 14 / 3
    assert _value(mse(fcst, obs)) == pytest.approx(14 / 3)


def test_inputs_are_not_modified():
    fcst = pd.Series([350.0, 20.0], name="forecast")
    obs = pd.Series([10.0, 350.0], name="observed")
    fcst_before = fcst.copy()
    obs_before = obs.copy()
    mse(fcst, obs, is_angular=True)
    pd.testing.assert_series_equal(fcst, fcst_before)
    pd.testing.assert_series_equal(obs, obs_before)


def test_default_is_not_angular():
    fcst = pd.Series([350.0])
    obs = pd.Series([10.0])
    # (350 - 10)^2 = 340^2 = 115600
    assert _value(mse(fcst, obs)) == pytest.approx(115600.0)


def test_angular_wraps_across_north_in_both_directions():
    fcst = pd.Series([350.0, 20.0])
    obs = pd.Series([10.0, 350.0])
    # circular differences: 20 and 30; (20^2 + 30^2) / 2 = (400 + 900) / 2 = 650
    assert _value(mse(fcst, obs, is_angular=True)) == pytest.approx(650.0)


def test_angular_without_wrapping_matches_plain_difference():
    fcst = pd.Series([100.0, 200.0])
    obs = pd.Series([90.0, 240.0])
    # differences 10 and 40; (100 + 1600) / 2 = 850
    assert _value(mse(fcst, obs, is_angular=True)) == pytest.approx(850.0)


def test_angular_opposite_directions():
    fcst = pd.Series([0.0, 270.0])
    obs = pd.Series([180.0, 90.0])
    # both separations are 180; (180^2 + 180^2) / 2 = 32400
    assert _value(mse(fcst, obs, is_angular=True)) == pytest.approx(32400.0)


def test_angular_zero_and_360_are_the_same_direction():
    fcst = pd.Series([0.0, 360.0])
    obs = pd.Series([360.0, 0.0])
    # circular differences are 0 and 0, so the mean square is 0
    assert _value(mse(fcst, obs, is_angular=True)) == pytest.approx(0.0)


# LOOKS WRONG: the Returns section (and the PandasType annotation) says a pandas.Series is returned, but the example shows np.float64; I would expect a scalar float to be documented, because all dimensions are reduced.
# NOT SETTLED: missing values (NaN) in fcst or obs; should those pairs be dropped from the mean and n, or should the result be NaN?
# NOT SETTLED: Series whose indexes differ in order or labels; should values be paired by index label or by position, and what happens to unmatched labels?
