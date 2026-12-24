# pandas is imported because the documented inputs (Series with a DatetimeIndex)
# cannot be built with numpy and pytest alone.
#
# Expected values use L_total = 1 - prod(1 - L_i). The equation as printed
# reduces to prod(1 - L_i), which is the fraction remaining, not the loss
# (see LOOKS WRONG at the end).
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors


def times(*hours):
    return pd.DatetimeIndex(
        [pd.Timestamp("2021-06-01") + pd.Timedelta(hours=h) for h in hours]
    )


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_two_losses_compound():
    index = times(0, 1, 2)
    a = pd.Series([0.1, 0.2, 0.5], index=index)
    b = pd.Series([0.2, 0.3, 0.5], index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8 = 1 - 0.72
        0.44,  # 1 - 0.8 * 0.7 = 1 - 0.56
        0.75,  # 1 - 0.5 * 0.5 = 1 - 0.25
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_compound():
    index = times(0, 1)
    a = pd.Series([0.1, 0.05], index=index)
    b = pd.Series([0.2, 0.10], index=index)
    c = pd.Series([0.3, 0.20], index=index)
    expected = [
        0.496,  # 1 - 0.9 * 0.8 * 0.7 = 1 - 0.504
        0.316,  # 1 - 0.95 * 0.90 * 0.80 = 1 - 0.684
    ]
    check(combine_loss_factors(index, a, b, c), index, expected)


def test_single_loss_is_returned_unchanged():
    index = times(0, 1)
    a = pd.Series([0.15, 0.4], index=index)
    expected = [
        0.15,  # 1 - (1 - 0.15)
        0.4,   # 1 - (1 - 0.4)
    ]
    check(combine_loss_factors(index, a), index, expected)


def test_order_of_losses_does_not_matter():
    index = times(0, 1)
    a = pd.Series([0.1, 0.3], index=index)
    b = pd.Series([0.25, 0.6], index=index)
    expected = [
        0.325,  # 1 - 0.9 * 0.75 = 1 - 0.675
        0.72,   # 1 - 0.7 * 0.4 = 1 - 0.28
    ]
    check(combine_loss_factors(index, a, b), index, expected)
    check(combine_loss_factors(index, b, a), index, expected)


def test_default_fill_is_forward_fill():
    index = times(0, 1, 2, 3)
    a = pd.Series([0.1, 0.3], index=times(0, 2))
    b = pd.Series([0.2] * 4, index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.28,  # a held at 0.1: 1 - 0.9 * 0.8
        0.44,  # 1 - 0.7 * 0.8
        0.44,  # a held at 0.3: 1 - 0.7 * 0.8
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_backward_fill():
    index = times(0, 1, 2)
    a = pd.Series([0.1, 0.3], index=times(0, 2))
    b = pd.Series([0.2] * 3, index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.44,  # a taken from hour 2: 1 - 0.7 * 0.8
        0.44,  # 1 - 0.7 * 0.8
    ]
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    check(result, index, expected)


def test_nearest_fill():
    index = times(1, 3)
    a = pd.Series([0.1, 0.3], index=times(0, 4))
    b = pd.Series([0.2, 0.2], index=index)
    expected = [
        0.28,  # hour 1 is nearest hour 0: 1 - 0.9 * 0.8
        0.44,  # hour 3 is nearest hour 4: 1 - 0.7 * 0.8
    ]
    result = combine_loss_factors(index, a, b, fill_method="nearest")
    check(result, index, expected)


def test_result_uses_requested_index():
    index = times(1, 2)
    a = pd.Series([0.1, 0.2, 0.3, 0.4], index=times(0, 1, 2, 3))
    b = pd.Series([0.5, 0.5, 0.5, 0.5], index=times(0, 1, 2, 3))
    expected = [
        0.6,   # 1 - 0.8 * 0.5 = 1 - 0.40
        0.65,  # 1 - 0.7 * 0.5 = 1 - 0.35
    ]
    check(combine_loss_factors(index, a, b), index, expected)


# LOOKS WRONG: the equation is L_total = 1 - [1 - Π(1 - L_i)], I would expect L_total = 1 - Π(1 - L_i), because the printed form reduces to the fraction remaining (0.72 instead of a 0.28 loss for losses of 0.1 and 0.2).
# LOOKS WRONG: the request says the documentation cites the source paper, I would expect a reference in it, but the docstring shown has none, so the method cannot be checked against a publication.

# NOT SETTLED: requested times that the fill cannot cover (e.g. before a series starts under 'ffill'), or NaN values already in a series, could give NaN or be treated as zero loss; which should the total be?
