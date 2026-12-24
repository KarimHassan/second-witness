# pandas is imported only because the function's inputs must be Series with a DatetimeIndex.
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod(1 - L_i), the compounded total loss.
# The equation as printed reduces to prod(1 - L_i), which is the fraction
# remaining rather than the loss (see the note at the end).


def times(*hours):
    return pd.DatetimeIndex(
        [pd.Timestamp("2021-06-01") + pd.Timedelta(hours=h) for h in hours]
    )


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
    index = times(0, 1)
    a = series([0, 1], [0.1, 0.2])
    b = series([0, 1], [0.05, 0.5])
    expected = [
        0.145,  # 1 - 0.90 * 0.95 = 1 - 0.855
        0.6,  # 1 - 0.80 * 0.50 = 1 - 0.40
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_are_compounded():
    index = times(0)
    a = series([0], [0.1])
    b = series([0], [0.2])
    c = series([0], [0.3])
    # 1 - 0.9 * 0.8 * 0.7 = 1 - 0.504 = 0.496
    check(combine_loss_factors(index, a, b, c), index, [0.496])


def test_order_of_losses_does_not_matter():
    index = times(0, 1)
    a = series([0, 1], [0.1, 0.3])
    b = series([0, 1], [0.2, 0.4])
    expected = [
        0.28,  # 1 - 0.9 * 0.8 = 1 - 0.72
        0.58,  # 1 - 0.7 * 0.6 = 1 - 0.42
    ]
    check(combine_loss_factors(index, a, b), index, expected)
    check(combine_loss_factors(index, b, a), index, expected)


def test_zero_loss_does_not_change_the_other():
    index = times(0, 1)
    a = series([0, 1], [0.15, 0.35])
    zero = series([0, 1], [0.0, 0.0])
    # 1 - (1 - a) * (1 - 0) = a
    check(combine_loss_factors(index, a, zero), index, [0.15, 0.35])


def test_total_loss_of_one_dominates():
    index = times(0)
    a = series([0], [1.0])
    b = series([0], [0.3])
    # 1 - 0.0 * 0.7 = 1
    check(combine_loss_factors(index, a, b), index, [1.0])


def test_default_fill_method_is_forward_fill():
    index = times(0, 1, 2, 3)
    a = series([0, 2], [0.1, 0.3])
    b = series([0, 2], [0.2, 0.4])
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.28,  # held from hour 0
        0.58,  # 1 - 0.7 * 0.6
        0.58,  # held from hour 2
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_explicit_forward_fill():
    index = times(0, 1, 2)
    a = series([0, 2], [0.1, 0.3])
    # hour 1 takes the hour 0 value
    result = combine_loss_factors(index, a, fill_method="ffill")
    check(result, index, [0.1, 0.1, 0.3])


def test_backward_fill():
    index = times(0, 1, 2)
    a = series([0, 2], [0.1, 0.3])
    b = series([0, 2], [0.2, 0.4])
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.58,  # taken from hour 2: 1 - 0.7 * 0.6
        0.58,  # 1 - 0.7 * 0.6
    ]
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    check(result, index, expected)


def test_nearest_fill():
    index = times(0, 1, 3, 4)
    a = series([0, 4], [0.1, 0.3])
    b = series([0, 4], [0.2, 0.4])
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.28,  # hour 1 is nearest to hour 0
        0.58,  # hour 3 is nearest to hour 4: 1 - 0.7 * 0.6
        0.58,  # 1 - 0.7 * 0.6
    ]
    result = combine_loss_factors(index, a, b, fill_method="nearest")
    check(result, index, expected)


def test_losses_with_different_indexes_are_each_forward_filled():
    index = times(0, 1, 2, 3)
    a = series([0, 2], [0.1, 0.3])
    b = series([0, 1, 3], [0.2, 0.4, 0.5])
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.46,  # 1 - 0.9 * 0.6
        0.58,  # 1 - 0.7 * 0.6
        0.65,  # 1 - 0.7 * 0.5
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_result_uses_requested_index_when_inputs_are_longer():
    index = times(1, 3)
    a = series([0, 1, 2, 3], [0.1, 0.2, 0.3, 0.4])
    b = series([0, 1, 2, 3], [0.5, 0.5, 0.5, 0.5])
    expected = [
        0.6,  # 1 - 0.8 * 0.5
        0.7,  # 1 - 0.6 * 0.5
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_off_grid_input_times_are_forward_filled():
    index = times(1, 2)
    a = series([0.5, 1.5], [0.1, 0.3])
    # hour 1 takes hour 0.5; hour 2 takes hour 1.5
    check(combine_loss_factors(index, a), index, [0.1, 0.3])


def test_inputs_are_not_modified():
    index = times(0, 1, 2)
    a = series([0, 2], [0.1, 0.3])
    original = a.copy()
    combine_loss_factors(index, a)
    assert a.index.equals(original.index)
    np.testing.assert_array_equal(a.to_numpy(), original.to_numpy())


# LOOKS WRONG: the equation is stated as L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining (two 10% losses give 0.81, not the total loss 0.19).

# NOT SETTLED: requested times that the fill method cannot reach (e.g. before a series' first value with ffill), should the result there be NaN, or should that series count as zero loss?
