import numpy as np
import pandas as pd
import pytest

from src.quantlib.var_backtest import violation_indicator


def check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.bool_
    assert result.shape == (len(expected),)
    np.testing.assert_array_equal(result, np.array(expected, dtype=bool))


def test_scalar_var_flags_only_losses_beyond_var():
    returns = np.array([-0.05, -0.02, 0.0, 0.04, -0.031])
    # threshold = -0.03
    # -0.05 < -0.03 T; -0.02 F; 0.0 F; 0.04 F; -0.031 < -0.03 T
    expected = [True, False, False, False, True]
    check(violation_indicator(returns, 0.03), expected)


def test_per_day_var_is_applied_elementwise():
    returns = np.array([-0.02, -0.02, -0.05, -0.05])
    var = np.array([0.01, 0.03, 0.04, 0.06])
    # -0.02 < -0.01 T; -0.02 < -0.03 F; -0.05 < -0.04 T; -0.05 < -0.06 F
    expected = [True, False, True, False]
    check(violation_indicator(returns, var), expected)


def test_loss_equal_to_var_is_not_a_breach():
    returns = np.array([-0.03, -0.01])
    var = np.array([0.03, 0.01])
    # -0.03 < -0.03 F; -0.01 < -0.01 F
    expected = [False, False]
    check(violation_indicator(returns, var), expected)


def test_values_just_either_side_of_var():
    returns = np.array([-0.030001, -0.029999])
    # -0.030001 < -0.03 T; -0.029999 < -0.03 F
    expected = [True, False]
    check(violation_indicator(returns, 0.03), expected)


def test_gains_larger_than_var_are_not_breaches():
    returns = np.array([0.05, 0.10])
    # 0.05 < -0.03 F; 0.10 < -0.03 F
    expected = [False, False]
    check(violation_indicator(returns, 0.03), expected)


def test_negative_scalar_var_is_taken_at_face_value():
    returns = np.array([-0.02, 0.005, 0.01, 0.02])
    # var = -0.01, threshold = -(-0.01) = 0.01
    # -0.02 < 0.01 T; 0.005 < 0.01 T; 0.01 < 0.01 F; 0.02 < 0.01 F
    expected = [True, True, False, False]
    check(violation_indicator(returns, -0.01), expected)


def test_negative_entry_in_var_array_is_not_flipped():
    returns = np.array([0.005, 0.005])
    var = np.array([-0.01, 0.01])
    # 0.005 < 0.01 T; 0.005 < -0.01 F
    expected = [True, False]
    check(violation_indicator(returns, var), expected)


def test_list_inputs():
    # -0.04 < -0.02 T; -0.01 < -0.02 F; -0.04 < -0.05 F
    expected = [True, False, False]
    check(violation_indicator([-0.04, -0.01, -0.04], [0.02, 0.02, 0.05]), expected)


def test_tuple_inputs():
    # -0.04 < -0.02 T; 0.01 < -0.02 F
    expected = [True, False]
    check(violation_indicator((-0.04, 0.01), (0.02, 0.02)), expected)


def test_series_with_identical_index():
    index = pd.date_range("2024-01-01", periods=3)
    returns = pd.Series([-0.04, -0.01, -0.06], index=index)
    var = pd.Series([0.02, 0.02, 0.07], index=index)
    # -0.04 < -0.02 T; -0.01 < -0.02 F; -0.06 < -0.07 F
    expected = [True, False, False]
    check(violation_indicator(returns, var), expected)


def test_series_returns_with_scalar_var():
    returns = pd.Series([-0.04, -0.01])
    # -0.04 < -0.02 T; -0.01 < -0.02 F
    expected = [True, False]
    check(violation_indicator(returns, 0.02), expected)


def test_mismatched_lengths_raise_value_error():
    with pytest.raises(ValueError):
        violation_indicator(np.array([-0.01, -0.02, -0.03]), np.array([0.02, 0.02]))


# NOT SETTLED: pd.Series inputs whose indexes differ in order or coverage can be paired by label or by position; should they be matched by label, matched by position, or rejected?
# NOT SETTLED: a missing value (NaN) in returns or var could count as no breach, be dropped, or be rejected; which should happen on a day with missing data?
