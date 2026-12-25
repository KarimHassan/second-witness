import numpy as np
import pandas as pd
import pytest

from src.quantlib.var_backtest import violation_indicator


def check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, np.array(expected, dtype=bool))


def test_scalar_var_flags_only_losses_beyond_var():
    returns = [-0.05, -0.02, 0.00, 0.04, -0.031]
    # -var = -0.03: -0.05 < -0.03 T; -0.02 F; 0.00 F; 0.04 F; -0.031 < -0.03 T
    check(violation_indicator(returns, 0.03), [True, False, False, False, True])


def test_loss_exactly_equal_to_var_is_not_a_breach():
    # -0.03 < -0.03 is False
    check(violation_indicator([-0.03, -0.03], 0.03), [False, False])


def test_adjacent_floats_around_the_threshold():
    just_worse = np.nextafter(-0.03, -1.0)
    just_better = np.nextafter(-0.03, 0.0)
    # just_worse < -0.03 T; just_better < -0.03 F
    check(violation_indicator([just_worse, just_better], 0.03), [True, False])


def test_time_varying_var_is_applied_elementwise():
    returns = np.array([-0.02, -0.02, -0.04, -0.04])
    var = np.array([0.01, 0.03, 0.05, 0.035])
    # thresholds -0.01, -0.03, -0.05, -0.035
    # -0.02 < -0.01 T; -0.02 < -0.03 F; -0.04 < -0.05 F; -0.04 < -0.035 T
    check(violation_indicator(returns, var), [True, False, False, True])


def test_gains_are_not_breaches_for_positive_var():
    # thresholds are -0.02; neither 0.02 nor 0.50 is below it
    check(violation_indicator([0.02, 0.50], [0.02, 0.02]), [False, False])


def test_negative_scalar_var_is_taken_at_face_value():
    returns = [-0.01, 0.00, 0.005, 0.01, 0.02]
    # var = -0.01 so -var = 0.01: T, T, T, 0.01 < 0.01 F, F
    check(violation_indicator(returns, -0.01), [True, True, True, False, False])


def test_negative_entry_in_var_series_is_not_flipped():
    returns = [0.01, 0.01]
    var = [-0.02, 0.02]
    # thresholds 0.02, -0.02: 0.01 < 0.02 T; 0.01 < -0.02 F
    check(violation_indicator(returns, var), [True, False])


def test_zero_var_flags_every_loss_only():
    # threshold 0: -0.001 < 0 T; 0 < 0 F; 0.001 < 0 F
    check(violation_indicator([-0.001, 0.0, 0.001], 0.0), [True, False, False])


def test_pandas_series_with_matching_index():
    index = pd.date_range("2024-01-01", periods=3)
    returns = pd.Series([-0.04, -0.01, -0.06], index=index)
    var = pd.Series([0.03, 0.03, 0.07], index=index)
    # -0.04 < -0.03 T; -0.01 < -0.03 F; -0.06 < -0.07 F
    check(violation_indicator(returns, var), [True, False, False])


def test_series_returns_with_scalar_var():
    returns = pd.Series([-0.10, 0.10])
    # -0.10 < -0.05 T; 0.10 < -0.05 F
    check(violation_indicator(returns, 0.05), [True, False])


def test_tuple_inputs_are_accepted():
    # -0.02 < -0.01 T; -0.02 < -0.03 F
    check(violation_indicator((-0.02, -0.02), (0.01, 0.03)), [True, False])


def test_inputs_are_not_modified():
    returns = np.array([-0.05, 0.01])
    var = np.array([-0.02, 0.02])
    violation_indicator(returns, var)
    np.testing.assert_array_equal(returns, np.array([-0.05, 0.01]))
    np.testing.assert_array_equal(var, np.array([-0.02, 0.02]))


def test_mismatched_lengths_raise_value_error():
    with pytest.raises(ValueError):
        violation_indicator([-0.01, -0.02, -0.03], [0.01, 0.02])


# NOT SETTLED: a missing (NaN) return or VaR forecast could give False, be dropped or raise; should such days be counted as non-breaches, excluded or rejected?
# NOT SETTLED: two pandas Series with differing or reordered indexes could be matched by label or by position; which is meant?
