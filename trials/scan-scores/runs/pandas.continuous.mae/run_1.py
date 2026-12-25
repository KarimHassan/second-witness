import numpy as np
import pandas as pd
import pytest

from scores.pandas.continuous import mae


def _value(result):
    arr = np.asarray(result)
    assert arr.size == 1
    return float(arr.item())


def _series(values, **kwargs):
    return pd.Series(values, dtype=float, **kwargs)


def test_documented_example():
    result = mae(_series([1.5, 0.7, 1.4]), _series([1.2, 0.8, 1.5]))
    # (|1.5-1.2| + |0.7-0.8| + |1.4-1.5|) / 3 = (0.3 + 0.1 + 0.1) / 3 = 0.5 / 3
    assert _value(result) == pytest.approx(0.5 / 3)


def test_opposite_signed_errors_do_not_cancel():
    result = mae(_series([2, -2, 5, -5]), _series([0, 0, 0, 0]))
    # (2 + 2 + 5 + 5) / 4 = 3.5
    assert _value(result) == pytest.approx(3.5)


def test_negative_values():
    result = mae(_series([-3, -10, 4]), _series([-1, -4, -4]))
    # (|-2| + |-6| + |8|) / 3 = 16 / 3
    assert _value(result) == pytest.approx(16 / 3)


def test_perfect_forecast_is_zero():
    values = _series([1.0, -2.5, 300.0])
    # (0 + 0 + 0) / 3 = 0
    assert _value(mae(values, values.copy())) == pytest.approx(0.0)


def test_single_pair():
    # |3 - 10| / 1 = 7
    assert _value(mae(_series([3]), _series([10]))) == pytest.approx(7.0)


def test_symmetric_in_arguments():
    fcst = _series([1, 8, 3])
    obs = _series([4, 2, 3])
    # (3 + 6 + 0) / 3 = 3
    assert _value(mae(fcst, obs)) == pytest.approx(3.0)
    assert _value(mae(obs, fcst)) == pytest.approx(3.0)


def test_integer_input_is_not_truncated():
    result = mae(pd.Series([1, 2]), pd.Series([2, 4]))
    # (1 + 2) / 2 = 1.5
    assert _value(result) == pytest.approx(1.5)


def test_shared_non_default_index():
    index = ["a", "b", "c"]
    result = mae(_series([10, 20, 30], index=index), _series([11, 18, 33], index=index))
    # (1 + 2 + 3) / 3 = 2
    assert _value(result) == pytest.approx(2.0)


def test_inputs_are_not_modified():
    fcst = _series([350, 10])
    obs = _series([10, 350])
    mae(fcst, obs, is_angular=True)
    pd.testing.assert_series_equal(fcst, _series([350, 10]))
    pd.testing.assert_series_equal(obs, _series([10, 350]))


def test_default_is_not_angular():
    result = mae(_series([350]), _series([10]))
    # |350 - 10| = 340
    assert _value(result) == pytest.approx(340.0)


def test_angular_wraps_across_north_both_directions():
    result = mae(_series([350, 5]), _series([10, 355]), is_angular=True)
    # circular differences: min(340, 20) = 20; min(350, 10) = 10; (20 + 10) / 2 = 15
    assert _value(result) == pytest.approx(15.0)


def test_angular_without_wrapping_matches_linear_difference():
    result = mae(_series([90, 200]), _series([60, 260]), is_angular=True)
    # (30 + 60) / 2 = 45
    assert _value(result) == pytest.approx(45.0)


def test_angular_opposite_directions():
    result = mae(_series([0, 270]), _series([180, 90]), is_angular=True)
    # (180 + 180) / 2 = 180
    assert _value(result) == pytest.approx(180.0)


def test_angular_zero_and_360_are_same_direction():
    result = mae(_series([0, 360]), _series([360, 0]), is_angular=True)
    # min(360, 0) = 0 for both pairs
    assert _value(result) == pytest.approx(0.0)


def test_angular_mixed_errors():
    result = mae(_series([1, 180, 300]), _series([359, 170, 30]), is_angular=True)
    # min(358, 2) = 2; 10; min(270, 90) = 90; (2 + 10 + 90) / 3 = 34
    assert _value(result) == pytest.approx(34.0)


# LOOKS WRONG: the Returns section says a pandas.Series is returned, but the example shows np.float64, so I would expect the return type to be documented as a float scalar.

# NOT SETTLED: missing values in fcst or obs: should a pair containing NaN be skipped from both the sum and n, or should the result be NaN?
# NOT SETTLED: Series whose index labels are reordered or only partly overlap: should pairs be matched by label or by position, and what happens to unmatched labels?
