import numpy as np
import pandas as pd
import pytest

from scores.pandas.continuous import mae


def _value(result):
    """Extract the single number, whether returned as a scalar or a length-1 object."""
    array = np.asarray(result)
    assert array.size == 1
    return float(array.item())


def test_documented_example():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # (|1.5-1.2| + |0.7-0.8| + |1.4-1.5|) / 3 = (0.3 + 0.1 + 0.1) / 3 = 0.5/3
    assert _value(mae(fcst, obs)) == pytest.approx(0.5 / 3)


def test_errors_of_opposite_sign_do_not_cancel():
    fcst = pd.Series([3.0, -3.0])
    obs = pd.Series([0.0, 0.0])
    # (|3| + |-3|) / 2 = 3
    assert _value(mae(fcst, obs)) == pytest.approx(3.0)


def test_mean_not_median_or_root_mean_square():
    fcst = pd.Series([1.0, 2.0, 13.0])
    obs = pd.Series([0.0, 0.0, 0.0])
    # (1 + 2 + 13) / 3 = 16/3; median would be 2, RMSE would be sqrt(174/3)
    assert _value(mae(fcst, obs)) == pytest.approx(16 / 3)


def test_perfect_forecast():
    data = pd.Series([-2.5, 0.0, 7.25])
    # (0 + 0 + 0) / 3 = 0
    assert _value(mae(data, data.copy())) == pytest.approx(0.0)


def test_symmetric_in_fcst_and_obs():
    fcst = pd.Series([1.0, 5.0, -4.0])
    obs = pd.Series([4.0, 3.0, 2.0])
    # (|-3| + |2| + |-6|) / 3 = 11/3
    assert _value(mae(fcst, obs)) == pytest.approx(11 / 3)
    assert _value(mae(obs, fcst)) == pytest.approx(11 / 3)


def test_single_pair():
    # |2 - 9| / 1 = 7
    assert _value(mae(pd.Series([2.0]), pd.Series([9.0]))) == pytest.approx(7.0)


def test_integer_input_gives_fractional_mean():
    fcst = pd.Series([1, 2])
    obs = pd.Series([0, 0])
    # (1 + 2) / 2 = 1.5
    assert _value(mae(fcst, obs)) == pytest.approx(1.5)


def test_default_is_not_angular():
    fcst = pd.Series([350.0])
    obs = pd.Series([10.0])
    # |350 - 10| = 340
    assert _value(mae(fcst, obs)) == pytest.approx(340.0)


def test_angular_wraps_across_north():
    fcst = pd.Series([350.0, 10.0])
    obs = pd.Series([10.0, 350.0])
    # each difference: min(340, 360-340) = 20; (20 + 20) / 2 = 20
    assert _value(mae(fcst, obs, is_angular=True)) == pytest.approx(20.0)


def test_angular_mixed_differences():
    fcst = pd.Series([90.0, 0.0, 315.0])
    obs = pd.Series([60.0, 270.0, 45.0])
    # 30; min(270, 90) = 90; min(270, 90) = 90; (30 + 90 + 90) / 3 = 70
    assert _value(mae(fcst, obs, is_angular=True)) == pytest.approx(70.0)


def test_angular_opposite_directions():
    fcst = pd.Series([0.0, 270.0])
    obs = pd.Series([180.0, 90.0])
    # (180 + 180) / 2 = 180
    assert _value(mae(fcst, obs, is_angular=True)) == pytest.approx(180.0)


def test_angular_zero_and_360_are_the_same_direction():
    fcst = pd.Series([360.0, 0.0])
    obs = pd.Series([0.0, 360.0])
    # both pairs are the same direction: (0 + 0) / 2 = 0
    assert _value(mae(fcst, obs, is_angular=True)) == pytest.approx(0.0)


# LOOKS WRONG: the Returns section says "pandas.Series" (signature also returns PandasType), but the example shows np.float64; I would expect the documented return type to be a float scalar, since all dimensions are reduced to one number.

# NOT SETTLED: missing values in fcst or obs, should a NaN pair be dropped from the mean or make the result NaN?
# NOT SETTLED: Series with different or reordered indexes, should values be paired by index label or by position, and what happens to unmatched labels?
