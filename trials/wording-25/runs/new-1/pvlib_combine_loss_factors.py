# pandas is imported in addition to pytest and numpy because the function
# only accepts pandas Series with a DatetimeIndex.
#
# The expected values use L_total = 1 - prod(1 - L_i). This is the compounded
# total loss. The docstring's equation as printed reduces to prod(1 - L_i),
# which is the fraction remaining (see the note at the end of the file).
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors


def hourly(periods, start="2021-01-01 00:00"):
    return pd.date_range(start, periods=periods, freq="60min")


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(
        result.to_numpy(dtype=float), expected, rtol=0, atol=1e-12
    )


def test_two_losses_are_compounded():
    index = hourly(3)
    a = pd.Series([0.10, 0.20, 0.30], index=index)
    b = pd.Series([0.05, 0.50, 0.10], index=index)
    expected = [
        0.145,  # 1 - 0.90 * 0.95 = 1 - 0.855
        0.600,  # 1 - 0.80 * 0.50 = 1 - 0.400
        0.370,  # 1 - 0.70 * 0.90 = 1 - 0.630
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_are_compounded():
    index = hourly(2)
    a = pd.Series([0.10, 0.20], index=index)
    b = pd.Series([0.20, 0.25], index=index)
    c = pd.Series([0.30, 0.50], index=index)
    expected = [
        0.496,  # 1 - 0.9 * 0.8 * 0.7 = 1 - 0.504
        0.700,  # 1 - 0.8 * 0.75 * 0.5 = 1 - 0.300
    ]
    check(combine_loss_factors(index, a, b, c), index, expected)


def test_single_loss_is_returned_unchanged():
    index = hourly(3)
    a = pd.Series([0.1, 0.25, 0.8], index=index)
    # 1 - (1 - L) = L
    check(combine_loss_factors(index, a), index, [0.1, 0.25, 0.8])


def test_zero_loss_does_not_change_the_other_loss():
    index = hourly(2)
    a = pd.Series([0.0, 0.0], index=index)
    b = pd.Series([0.15, 0.35], index=index)
    # 1 - 1.0 * (1 - b) = b
    check(combine_loss_factors(index, a, b), index, [0.15, 0.35])


def test_total_loss_in_one_factor_gives_total_loss():
    index = hourly(2)
    a = pd.Series([1.0, 1.0], index=index)
    b = pd.Series([0.2, 0.7], index=index)
    # 1 - 0.0 * (1 - b) = 1
    check(combine_loss_factors(index, a, b), index, [1.0, 1.0])


def test_order_of_losses_does_not_matter():
    index = hourly(2)
    a = pd.Series([0.1, 0.4], index=index)
    b = pd.Series([0.3, 0.2], index=index)
    expected = [
        0.37,  # 1 - 0.9 * 0.7 = 1 - 0.63
        0.52,  # 1 - 0.6 * 0.8 = 1 - 0.48
    ]
    check(combine_loss_factors(index, a, b), index, expected)
    check(combine_loss_factors(index, b, a), index, expected)


def test_default_fill_method_is_forward_fill():
    index = hourly(5)
    a = pd.Series([0.1, 0.3], index=index[[0, 3]])
    b = pd.Series([0.2] * 5, index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.28,  # a held at 0.1
        0.28,  # a held at 0.1
        0.44,  # 1 - 0.7 * 0.8
        0.44,  # a held at 0.3
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_backward_fill():
    index = hourly(4)
    a = pd.Series([0.1, 0.3], index=index[[0, 3]])
    b = pd.Series([0.2] * 4, index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.44,  # a taken from next point, 0.3: 1 - 0.7 * 0.8
        0.44,  # same
        0.44,  # 1 - 0.7 * 0.8
    ]
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    check(result, index, expected)


def test_nearest_fill():
    index = hourly(4)
    a = pd.Series([0.1, 0.3], index=index[[0, 3]])
    b = pd.Series([0.2] * 4, index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.28,  # 1 h from 00:00, 2 h from 03:00, so a = 0.1
        0.44,  # 2 h from 00:00, 1 h from 03:00, so a = 0.3
        0.44,  # 1 - 0.7 * 0.8
    ]
    result = combine_loss_factors(index, a, b, fill_method="nearest")
    check(result, index, expected)


def test_forward_fill_from_timestamp_before_requested_index():
    index = hourly(3, start="2021-01-01 12:00")
    a = pd.Series(
        [0.1, 0.5],
        index=pd.DatetimeIndex(["2021-01-01", "2021-01-02"]),
    )
    # the latest value at or before each requested time is 0.1
    check(combine_loss_factors(index, a), index, [0.1, 0.1, 0.1])


@pytest.mark.parametrize("fill_method", ["ffill", "bfill", "nearest"])
def test_result_is_restricted_to_requested_index(fill_method):
    source = hourly(5)
    index = source[1:4]
    a = pd.Series([0.9, 0.1, 0.2, 0.3, 0.9], index=source)
    b = pd.Series([0.9, 0.5, 0.5, 0.5, 0.9], index=source)
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.60,  # 1 - 0.8 * 0.5
        0.65,  # 1 - 0.7 * 0.5
    ]
    result = combine_loss_factors(index, a, b, fill_method=fill_method)
    check(result, index, expected)


# LOOKS WRONG: the equation is L_total = 1 - [1 - Π(1 - L_i)], I would expect L_total = 1 - Π(1 - L_i), because the printed form reduces to the fraction remaining, so a single 10% loss would give a total loss of 0.9.

# NOT SETTLED: a requested time has no fill value (e.g. before a series' first timestamp with 'ffill'); should the total there be NaN, or should that series count as zero loss?

# WORDING: "must each be a series" should read "must each be a Series".
