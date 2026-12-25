import numpy as np
import pandas as pd
import pytest

from src.quantlib.var_backtest import violation_indicator


def assert_flags(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, np.array(expected, dtype=bool))


def test_scalar_var_flags_only_losses_beyond_var():
    returns = np.array([-0.03, -0.01, 0.02, 0.0])
    result = violation_indicator(returns, 0.02)
    # threshold -0.02: -0.03 < -0.02 T; -0.01 F; 0.02 F; 0.0 F
    assert_flags(result, [True, False, False, False])


def test_loss_exactly_equal_to_var_is_not_a_breach():
    returns = np.array([-0.03, -0.02])
    var = np.array([0.03, 0.02])
    result = violation_indicator(returns, var)
    # -0.03 < -0.03 F; -0.02 < -0.02 F
    assert_flags(result, [False, False])


def test_losses_just_either_side_of_var():
    returns = np.array([-0.030001, -0.029999])
    result = violation_indicator(returns, 0.03)
    # -0.030001 < -0.03 T; -0.029999 < -0.03 F
    assert_flags(result, [True, False])


def test_large_gains_are_not_breaches():
    returns = np.array([0.05, 0.10])
    result = violation_indicator(returns, 0.02)
    # 0.05 < -0.02 F; 0.10 < -0.02 F
    assert_flags(result, [False, False])


def test_per_day_var_is_applied_elementwise():
    returns = np.array([-0.02, -0.02, -0.05, -0.05])
    var = np.array([0.01, 0.03, 0.04, 0.06])
    result = violation_indicator(returns, var)
    # -0.02 < -0.01 T; -0.02 < -0.03 F; -0.05 < -0.04 T; -0.05 < -0.06 F
    assert_flags(result, [True, False, True, False])


def test_negative_scalar_var_is_taken_at_face_value():
    returns = np.array([0.01, 0.03, -0.01])
    result = violation_indicator(returns, -0.02)
    # threshold -(-0.02) = 0.02: 0.01 < 0.02 T; 0.03 < 0.02 F; -0.01 < 0.02 T
    assert_flags(result, [True, False, True])


def test_negative_var_entry_is_not_flipped():
    returns = np.array([0.01, 0.01])
    var = np.array([-0.02, 0.02])
    result = violation_indicator(returns, var)
    # 0.01 < 0.02 T; 0.01 < -0.02 F
    assert_flags(result, [True, False])


def test_plain_sequences_are_accepted():
    result = violation_indicator([-0.04, 0.01, -0.01], [0.03, 0.03, 0.005])
    # -0.04 < -0.03 T; 0.01 < -0.03 F; -0.01 < -0.005 T
    assert_flags(result, [True, False, True])


def test_series_with_matching_index_returns_boolean_array():
    index = pd.date_range("2024-01-01", periods=3)
    returns = pd.Series([-0.04, -0.01, -0.03], index=index)
    var = pd.Series([0.02, 0.02, 0.02], index=index)
    result = violation_indicator(returns, var)
    # -0.04 < -0.02 T; -0.01 < -0.02 F; -0.03 < -0.02 T
    assert_flags(result, [True, False, True])


def test_mismatched_lengths_raise_value_error():
    with pytest.raises(ValueError):
        violation_indicator(np.array([-0.01, -0.02, -0.03]), np.array([0.02, 0.02]))


# NOT SETTLED: When returns and VaR are Series with different or reordered indexes, should they be matched by label, matched by position, or rejected?
# NOT SETTLED: When a return or VaR forecast is NaN (a missing day), should that day be dropped, reported as no breach, or raise an error?
