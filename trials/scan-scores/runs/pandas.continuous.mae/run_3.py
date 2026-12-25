import numpy as np
import pytest
import pandas as pd

from scores.pandas.continuous import mae


def _scalar(result):
    # Accept a scalar or a one-element Series; both hold a single number.
    values = np.asarray(result, dtype=float)
    assert values.size == 1
    return values.item()


def test_documented_example():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # (|1.5-1.2| + |0.7-0.8| + |1.4-1.5|) / 3 = (0.3 + 0.1 + 0.1) / 3 = 0.5 / 3
    assert _scalar(mae(fcst, obs)) == pytest.approx(0.5 / 3)


def test_mixed_sign_errors_do_not_cancel():
    fcst = pd.Series([1.0, 5.0, -2.0, 4.0])
    obs = pd.Series([3.0, 2.0, 2.0, 4.0])
    # (|-2| + |3| + |-4| + |0|) / 4 = 9 / 4 = 2.25
    assert _scalar(mae(fcst, obs)) == pytest.approx(2.25)


def test_perfect_forecast_is_zero():
    data = pd.Series([1.5, -3.0, 100.0])
    # (0 + 0 + 0) / 3 = 0
    assert _scalar(mae(data, data.copy())) == pytest.approx(0.0)


def test_single_pair():
    # |2 - 7| / 1 = 5
    assert _scalar(mae(pd.Series([2.0]), pd.Series([7.0]))) == pytest.approx(5.0)


def test_integer_input_gives_fractional_mean():
    fcst = pd.Series([1, 2])
    obs = pd.Series([2, 4])
    # (|-1| + |-2|) / 2 = 1.5
    assert _scalar(mae(fcst, obs)) == pytest.approx(1.5)


def test_swapping_fcst_and_obs_gives_same_value():
    fcst = pd.Series([10.0, 0.0, 3.0])
    obs = pd.Series([4.0, 1.0, 5.0])
    # (6 + 1 + 2) / 3 = 3
    assert _scalar(mae(fcst, obs)) == pytest.approx(3.0)
    assert _scalar(mae(obs, fcst)) == pytest.approx(3.0)


def test_default_is_not_angular():
    fcst = pd.Series([350.0])
    obs = pd.Series([10.0])
    # |350 - 10| = 340
    assert _scalar(mae(fcst, obs)) == pytest.approx(340.0)
    assert _scalar(mae(fcst, obs, is_angular=False)) == pytest.approx(340.0)


def test_angular_wraps_across_north():
    fcst = pd.Series([350.0, 10.0])
    obs = pd.Series([10.0, 340.0])
    # circular differences: min(340, 20) = 20; min(330, 30) = 30; mean = 25
    assert _scalar(mae(fcst, obs, is_angular=True)) == pytest.approx(25.0)


def test_angular_without_wrapping():
    fcst = pd.Series([30.0, 100.0])
    obs = pd.Series([50.0, 60.0])
    # (20 + 40) / 2 = 30
    assert _scalar(mae(fcst, obs, is_angular=True)) == pytest.approx(30.0)


def test_angular_opposite_directions():
    fcst = pd.Series([0.0, 270.0])
    obs = pd.Series([180.0, 90.0])
    # (180 + 180) / 2 = 180
    assert _scalar(mae(fcst, obs, is_angular=True)) == pytest.approx(180.0)


def test_angular_zero_and_360_are_same_direction():
    fcst = pd.Series([360.0, 0.0])
    obs = pd.Series([0.0, 360.0])
    # both pairs point the same way: (0 + 0) / 2 = 0
    assert _scalar(mae(fcst, obs, is_angular=True)) == pytest.approx(0.0)


def test_angular_differences_are_taken_before_averaging():
    fcst = pd.Series([359.0, 1.0, 180.0])
    obs = pd.Series([1.0, 359.0, 90.0])
    # (2 + 2 + 90) / 3 = 94 / 3
    assert _scalar(mae(fcst, obs, is_angular=True)) == pytest.approx(94.0 / 3)


# LOOKS WRONG: Returns says "pandas.Series" containing a single number (signature also returns PandasType), but the example shows `np.float64(...)`; I would expect the documented return type to be a float scalar, since a np.float64 is not a Series.
# NOT SETTLED: Missing values are not mentioned; should a pair with NaN in fcst or obs be skipped from the mean, or make the result NaN?
# NOT SETTLED: Series with differing or reordered index labels are not covered; should values be paired by index label (and how are unmatched labels treated) or by position?
