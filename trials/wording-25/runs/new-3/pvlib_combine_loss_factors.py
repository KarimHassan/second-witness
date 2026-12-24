import numpy as np
import pandas as pd  # required: the function only accepts pandas inputs
import pytest

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod(1 - L_i), the standard compounding of
# fractional losses. The printed equation does not reduce to this (see the end).


def times(*hours):
    return pd.DatetimeIndex([f"2021-06-01 {h:02d}:00" for h in hours])


def series(hours, values):
    return pd.Series(values, index=times(*hours), dtype=float)


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = times(0, 1, 2)
    loss = series([0, 1, 2], [0.1, 0.25, 0.4])
    # 1 - (1 - L) = L
    check(combine_loss_factors(index, loss), index, [0.1, 0.25, 0.4])


def test_two_losses_are_compounded():
    index = times(0, 1, 2)
    a = series([0, 1, 2], [0.1, 0.2, 0.3])
    b = series([0, 1, 2], [0.05, 0.1, 0.5])
    expected = [
        0.145,  # 1 - 0.9 * 0.95
        0.28,   # 1 - 0.8 * 0.9
        0.65,   # 1 - 0.7 * 0.5
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_are_compounded():
    index = times(0)
    a = series([0], [0.1])
    b = series([0], [0.2])
    c = series([0], [0.3])
    # 1 - 0.9 * 0.8 * 0.7 = 0.496
    check(combine_loss_factors(index, a, b, c), index, [0.496])


def test_order_of_losses_does_not_matter():
    index = times(0, 1)
    a = series([0, 1], [0.1, 0.2])
    b = series([0, 1], [0.3, 0.4])
    # 1 - 0.9 * 0.7 = 0.37; 1 - 0.8 * 0.6 = 0.52
    check(combine_loss_factors(index, a, b), index, [0.37, 0.52])
    check(combine_loss_factors(index, b, a), index, [0.37, 0.52])


def test_zero_loss_has_no_effect():
    index = times(0, 1)
    a = series([0, 1], [0.0, 0.0])
    b = series([0, 1], [0.2, 0.7])
    # 1 - 1 * 0.8 = 0.2; 1 - 1 * 0.3 = 0.7
    check(combine_loss_factors(index, a, b), index, [0.2, 0.7])


def test_total_loss_dominates():
    index = times(0)
    a = series([0], [1.0])
    b = series([0], [0.3])
    # 1 - 0 * 0.7 = 1
    check(combine_loss_factors(index, a, b), index, [1.0])


def test_default_fill_is_forward():
    index = times(0, 1, 2, 3)
    loss = series([0, 2], [0.1, 0.3])
    # 01:00 takes 00:00 value; 03:00 takes 02:00 value
    check(combine_loss_factors(index, loss), index, [0.1, 0.1, 0.3, 0.3])


def test_backward_fill():
    index = times(0, 1, 2, 3)
    loss = series([1, 3], [0.1, 0.3])
    # 00:00 takes 01:00 value; 02:00 takes 03:00 value
    result = combine_loss_factors(index, loss, fill_method="bfill")
    check(result, index, [0.1, 0.1, 0.3, 0.3])


def test_nearest_fill():
    index = times(0, 1, 2, 3)
    loss = series([0, 3], [0.1, 0.3])
    # 01:00 is nearest 00:00; 02:00 is nearest 03:00
    result = combine_loss_factors(index, loss, fill_method="nearest")
    check(result, index, [0.1, 0.1, 0.3, 0.3])


def test_result_uses_requested_subset_of_times():
    index = times(0, 2, 4)
    loss = series([0, 1, 2, 3, 4], [0.1, 0.2, 0.3, 0.4, 0.5])
    # values at 00:00, 02:00, 04:00
    check(combine_loss_factors(index, loss), index, [0.1, 0.3, 0.5])


def test_forward_fill_applies_to_each_series_with_different_times():
    index = times(0, 1, 2, 3)
    a = series([0, 2], [0.1, 0.2])
    b = series([0, 1], [0.5, 0.4])
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.46,  # 1 - 0.9 * 0.6
        0.52,  # 1 - 0.8 * 0.6
        0.52,  # 1 - 0.8 * 0.6
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_backward_fill_applies_to_each_series_with_different_times():
    index = times(0, 1, 2, 3)
    a = series([1, 3], [0.1, 0.2])
    b = series([2, 3], [0.5, 0.4])
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.55,  # 1 - 0.9 * 0.5
        0.60,  # 1 - 0.8 * 0.5
        0.52,  # 1 - 0.8 * 0.6
    ]
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    check(result, index, expected)


# LOOKS WRONG: L_total = 1 - [1 - prod(1 - L_i)] is stated, expected L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining (a single 10 % loss would give 0.9).

# NOT SETTLED: a requested time where a series has no value to fill from (e.g. before its first sample with 'ffill'), should that loss count as zero or should the total be NaN?
