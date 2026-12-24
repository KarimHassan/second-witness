# pandas is imported only because the function's inputs must be Series with a DatetimeIndex.
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors


def times(*hours):
    return pd.DatetimeIndex([f"2021-06-01 {h}" for h in hours])


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_as_the_total_loss():
    index = times("00:00", "01:00")
    loss = pd.Series([0.1, 0.25], index=index)
    # 1 - (1 - 0.1) = 0.1; 1 - (1 - 0.25) = 0.25
    check(combine_loss_factors(index, loss), index, [0.1, 0.25])


def test_two_losses_are_compounded():
    index = times("00:00", "01:00")
    a = pd.Series([0.1, 0.5], index=index)
    b = pd.Series([0.2, 0.5], index=index)
    # 1 - 0.9 * 0.8 = 0.28; 1 - 0.5 * 0.5 = 0.75
    check(combine_loss_factors(index, a, b), index, [0.28, 0.75])


def test_three_losses_are_compounded():
    index = times("00:00")
    a = pd.Series([0.1], index=index)
    b = pd.Series([0.2], index=index)
    c = pd.Series([0.3], index=index)
    # 1 - 0.9 * 0.8 * 0.7 = 1 - 0.504 = 0.496
    check(combine_loss_factors(index, a, b, c), index, [0.496])


def test_order_of_losses_does_not_matter():
    index = times("00:00")
    a = pd.Series([0.05], index=index)
    b = pd.Series([0.4], index=index)
    # 1 - 0.95 * 0.6 = 0.43
    check(combine_loss_factors(index, a, b), index, [0.43])
    check(combine_loss_factors(index, b, a), index, [0.43])


def test_zero_loss_does_not_change_the_other_loss():
    index = times("00:00")
    a = pd.Series([0.0], index=index)
    b = pd.Series([0.3], index=index)
    # 1 - 1.0 * 0.7 = 0.3
    check(combine_loss_factors(index, a, b), index, [0.3])


def test_total_loss_from_a_complete_loss_is_one():
    index = times("00:00")
    a = pd.Series([1.0], index=index)
    b = pd.Series([0.3], index=index)
    # 1 - 0.0 * 0.7 = 1.0
    check(combine_loss_factors(index, a, b), index, [1.0])


def test_default_fill_is_forward_fill():
    loss = pd.Series([0.1, 0.3], index=times("00:00", "02:00"))
    index = times("00:00", "01:00", "02:00", "03:00")
    # last value at or before each time: 0.1, 0.1, 0.3, 0.3
    check(combine_loss_factors(index, loss), index, [0.1, 0.1, 0.3, 0.3])


def test_backward_fill():
    loss = pd.Series([0.1, 0.3], index=times("00:00", "02:00"))
    index = times("00:00", "01:00", "02:00")
    # first value at or after each time: 0.1, 0.3, 0.3
    result = combine_loss_factors(index, loss, fill_method="bfill")
    check(result, index, [0.1, 0.3, 0.3])


def test_nearest_fill():
    loss = pd.Series([0.1, 0.3], index=times("00:00", "03:00"))
    index = times("00:00", "01:00", "02:00", "03:00")
    # nearest value in time: 0.1, 0.1, 0.3, 0.3
    result = combine_loss_factors(index, loss, fill_method="nearest")
    check(result, index, [0.1, 0.1, 0.3, 0.3])


def test_target_times_between_observations():
    loss = pd.Series([0.1, 0.3], index=times("00:00", "02:00"))
    index = times("00:30", "02:30")
    # last value at or before each time: 0.1, 0.3
    check(combine_loss_factors(index, loss), index, [0.1, 0.3])


def test_coarser_target_index():
    loss = pd.Series([0.1, 0.2, 0.3], index=times("00:00", "01:00", "02:00"))
    index = times("00:00", "02:00")
    # values at the requested times: 0.1, 0.3
    check(combine_loss_factors(index, loss), index, [0.1, 0.3])


def test_losses_with_different_time_indexes_are_each_filled():
    a = pd.Series([0.1, 0.3], index=times("00:00", "02:00"))
    b = pd.Series([0.2, 0.4, 0.5], index=times("00:00", "01:00", "03:00"))
    index = times("00:00", "01:00", "02:00", "03:00")
    # a filled: 0.1, 0.1, 0.3, 0.3; b filled: 0.2, 0.4, 0.4, 0.5
    # 1 - 0.9*0.8 = 0.28; 1 - 0.9*0.6 = 0.46
    # 1 - 0.7*0.6 = 0.58; 1 - 0.7*0.5 = 0.65
    check(combine_loss_factors(index, a, b), index, [0.28, 0.46, 0.58, 0.65])


# LOOKS WRONG: the equation is L_total = 1 - [1 - Π(1 - L_i)], I would expect L_total = 1 - Π(1 - L_i), because the stated form reduces to the remaining fraction Π(1 - L_i), not the total loss (the tests use the expected form).
# LOOKS WRONG: the documentation is said to cite the source paper, but the text given contains no citation, so the equation cannot be checked against a named source.

# NOT SETTLED: target times that a loss series cannot fill (for example before its first value with 'ffill'), should the total there be NaN, or should that loss count as zero?
# NOT SETTLED: a NaN already present in an input series, should it be filled by fill_method, make the total NaN, or count as zero loss?
