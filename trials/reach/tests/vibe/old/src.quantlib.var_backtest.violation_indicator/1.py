import numpy as np
import pandas as pd
import pytest

from src.quantlib.var_backtest import violation_indicator


def check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, np.array(expected, dtype=bool))


def test_scalar_var_flags_only_losses_beyond_var():
    returns = np.array([-0.05, -0.02, 0.00, 0.04])
    # -var = -0.03: -0.05 < -0.03 True; -0.02, 0.00, 0.04 are not below -0.03
    check(violation_indicator(returns, 0.03), [True, False, False, False])


def test_loss_equal_to_var_is_not_a_breach():
    returns = np.array([-0.03, -0.030001, -0.029999])
    # -0.03 < -0.03 False; -0.030001 < -0.03 True; -0.029999 < -0.03 False
    check(violation_indicator(returns, 0.03), [False, True, False])


def test_large_gain_is_not_a_breach():
    returns = np.array([0.10, 0.03])
    # 0.10 < -0.03 False; 0.03 < -0.03 False
    check(violation_indicator(returns, 0.03), [False, False])


def test_per_day_var_is_compared_elementwise():
    returns = np.array([-0.02, -0.02, -0.05, -0.01])
    var = np.array([0.01, 0.03, 0.05, 0.005])
    # -0.02 < -0.01 True; -0.02 < -0.03 False
    # -0.05 < -0.05 False; -0.01 < -0.005 True
    check(violation_indicator(returns, var), [True, False, False, True])


def test_negative_var_is_taken_at_face_value():
    returns = np.array([-0.005, 0.005, 0.01, 0.02])
    # -var = 0.01: -0.005 < 0.01 True; 0.005 < 0.01 True
    # 0.01 < 0.01 False; 0.02 < 0.01 False
    check(violation_indicator(returns, -0.01), [True, True, False, False])


def test_negative_entry_in_var_array_is_not_flipped():
    returns = np.array([0.005, 0.005])
    var = np.array([-0.01, 0.01])
    # 0.005 < 0.01 True; 0.005 < -0.01 False
    check(violation_indicator(returns, var), [True, False])


def test_list_inputs():
    # -0.04 < -0.02 True; -0.01 < -0.02 False
    check(violation_indicator([-0.04, -0.01], [0.02, 0.02]), [True, False])


def test_tuple_inputs():
    # -0.01 < -0.02 False; -0.04 < -0.02 True
    check(violation_indicator((-0.01, -0.04), (0.02, 0.02)), [False, True])


def test_series_inputs_with_matching_index():
    index = pd.date_range("2024-01-01", periods=3)
    returns = pd.Series([-0.04, 0.01, -0.02], index=index)
    var = pd.Series([0.03, 0.03, 0.01], index=index)
    # -0.04 < -0.03 True; 0.01 < -0.03 False; -0.02 < -0.01 True
    check(violation_indicator(returns, var), [True, False, True])


def test_series_returns_with_scalar_var():
    returns = pd.Series([-0.01, -0.06])
    # -0.01 < -0.05 False; -0.06 < -0.05 True
    check(violation_indicator(returns, 0.05), [False, True])


def test_inputs_are_not_modified():
    returns = np.array([-0.04, 0.01])
    var = np.array([-0.02, 0.03])
    violation_indicator(returns, var)
    np.testing.assert_array_equal(returns, np.array([-0.04, 0.01]))
    np.testing.assert_array_equal(var, np.array([-0.02, 0.03]))


def test_mismatched_lengths_raise_value_error():
    with pytest.raises(ValueError):
        violation_indicator(np.array([-0.01, -0.02, -0.03]), np.array([0.02, 0.02]))


# NOT SETTLED: pandas inputs with different or reordered indexes: should they be matched by label, matched by position, or rejected?
# NOT SETTLED: missing values (NaN) in returns or VaR: should the day be dropped, flagged False, or raise an error?
