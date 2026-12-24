# pandas is imported because the function only accepts pandas Series and a
# DatetimeIndex, so its inputs cannot be built with numpy and pytest alone.
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod(1 - L_i), the compounded total loss.
# The equation as printed in the docstring differs (see the note at the end).


def hourly(periods):
    return pd.date_range("2021-06-01 00:00", periods=periods, freq="h")


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = hourly(3)
    loss = pd.Series([0.0, 0.1, 0.5], index=index)
    # 1 - (1 - L) = L
    check(combine_loss_factors(index, loss), index, [0.0, 0.1, 0.5])


def test_two_losses_compound():
    index = hourly(3)
    a = pd.Series([0.0, 0.1, 0.5], index=index)
    b = pd.Series([0.2, 0.3, 0.4], index=index)
    expected = [
        0.20,  # 1 - 1.0 * 0.8
        0.37,  # 1 - 0.9 * 0.7
        0.70,  # 1 - 0.5 * 0.6
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_compound():
    index = hourly(2)
    a = pd.Series(0.1, index=index)
    b = pd.Series(0.2, index=index)
    c = pd.Series(0.5, index=index)
    # 1 - 0.9 * 0.8 * 0.5 = 0.64
    check(combine_loss_factors(index, a, b, c), index, [0.64, 0.64])


def test_order_of_losses_does_not_matter():
    index = hourly(2)
    a = pd.Series([0.1, 0.25], index=index)
    b = pd.Series([0.2, 0.5], index=index)
    expected = [
        0.28,   # 1 - 0.9 * 0.8
        0.625,  # 1 - 0.75 * 0.5
    ]
    check(combine_loss_factors(index, a, b), index, expected)
    check(combine_loss_factors(index, b, a), index, expected)


@pytest.mark.parametrize("other", [0.0, 0.3, 0.9])
def test_total_loss_in_one_factor_gives_total_loss(other):
    index = hourly(2)
    full = pd.Series(1.0, index=index)
    partial = pd.Series(other, index=index)
    # 1 - (1 - 1) * (1 - other) = 1
    check(combine_loss_factors(index, full, partial), index, [1.0, 1.0])


def test_default_fill_method_is_forward_fill():
    index = hourly(6)
    loss = pd.Series([0.1, 0.3], index=index[[0, 3]])
    # hours 0-2 take the hour 0 value, hours 3-5 take the hour 3 value
    expected = [0.1, 0.1, 0.1, 0.3, 0.3, 0.3]
    check(combine_loss_factors(index, loss), index, expected)


def test_backward_fill():
    index = hourly(4)
    loss = pd.Series([0.1, 0.3], index=index[[0, 3]])
    # hours 1-2 take the next value, at hour 3
    expected = [0.1, 0.3, 0.3, 0.3]
    result = combine_loss_factors(index, loss, fill_method="bfill")
    check(result, index, expected)


def test_nearest_fill():
    index = hourly(4)
    loss = pd.Series([0.1, 0.3], index=index[[0, 3]])
    # hour 1 is nearest to hour 0, hour 2 is nearest to hour 3
    expected = [0.1, 0.1, 0.3, 0.3]
    result = combine_loss_factors(index, loss, fill_method="nearest")
    check(result, index, expected)


def test_losses_with_different_timestamps_are_aligned_before_compounding():
    index = hourly(4)
    a = pd.Series([0.1, 0.3], index=index[[0, 2]])  # [0.1, 0.1, 0.3, 0.3]
    b = pd.Series([0.2, 0.4], index=index[[0, 1]])  # [0.2, 0.4, 0.4, 0.4]
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.46,  # 1 - 0.9 * 0.6
        0.58,  # 1 - 0.7 * 0.6
        0.58,  # 1 - 0.7 * 0.6
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_output_follows_requested_index_between_loss_timestamps():
    loss_index = hourly(2)
    loss = pd.Series([0.1, 0.3], index=loss_index)
    index = loss_index + pd.Timedelta("30min")
    # 00:30 takes the 00:00 value, 01:30 takes the 01:00 value
    check(combine_loss_factors(index, loss), index, [0.1, 0.3])


def test_inputs_are_not_modified():
    index = hourly(3)
    loss = pd.Series([0.1, 0.3], index=index[[0, 2]])
    original = loss.copy()
    combine_loss_factors(index, loss)
    assert loss.index.equals(original.index)
    np.testing.assert_array_equal(loss.to_numpy(), original.to_numpy())


# LOOKS WRONG: the equation is L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining (a single 10% loss would give 0.9), not the total loss.

# NOT SETTLED: requested times with no source value in the fill direction (e.g. before the first sample with 'ffill'), should the result be NaN, or should that loss count as zero?
# NOT SETTLED: losses sampled more finely than `index`, should "resampled" mean picking values by the fill method, or aggregating (e.g. averaging) over each output interval?
