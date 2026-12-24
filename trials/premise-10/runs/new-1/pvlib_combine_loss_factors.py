import numpy as np
import pandas as pd  # required: the function only accepts pandas Series and DatetimeIndex
import pytest

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod(1 - L_i). The equation as printed has an
# extra "1 -" that would return the remaining fraction instead of the loss.


def _times(*hours):
    return pd.DatetimeIndex([pd.Timestamp(2024, 1, 1, h) for h in hours])


def _check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(dtype=float), expected,
                               rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = _times(0, 1, 2)
    loss = pd.Series([0.1, 0.25, 0.4], index=index)
    # 1 - (1 - L) = L
    _check(combine_loss_factors(index, loss), index, [0.1, 0.25, 0.4])


def test_two_losses_compound():
    index = _times(0, 1)
    a = pd.Series([0.1, 0.3], index=index)
    b = pd.Series([0.2, 0.5], index=index)
    expected = [0.28,  # 1 - 0.9 * 0.8 = 1 - 0.72
                0.65]  # 1 - 0.7 * 0.5 = 1 - 0.35
    _check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_compound():
    index = _times(0)
    a = pd.Series([0.1], index=index)
    b = pd.Series([0.2], index=index)
    c = pd.Series([0.5], index=index)
    # 1 - 0.9 * 0.8 * 0.5 = 1 - 0.36
    _check(combine_loss_factors(index, a, b, c), index, [0.64])


def test_order_of_losses_does_not_matter():
    index = _times(0, 1)
    a = pd.Series([0.1, 0.3], index=index)
    b = pd.Series([0.2, 0.5], index=index)
    # 1 - 0.9 * 0.8 = 0.28; 1 - 0.7 * 0.5 = 0.65
    _check(combine_loss_factors(index, b, a), index, [0.28, 0.65])


def test_losses_with_same_name_are_both_applied():
    index = _times(0)
    a = pd.Series([0.1], index=index, name="loss")
    b = pd.Series([0.2], index=index, name="loss")
    # 1 - 0.9 * 0.8 = 0.28
    _check(combine_loss_factors(index, a, b), index, [0.28])


def test_default_fill_is_forward():
    index = _times(0, 1, 2, 3)
    a = pd.Series([0.1, 0.3], index=_times(0, 2))
    b = pd.Series([0.2], index=_times(0))
    expected = [0.28,  # 1 - 0.9 * 0.8
                0.28,  # a held at 0.1, b held at 0.2
                0.44,  # 1 - 0.7 * 0.8 = 1 - 0.56
                0.44]  # both held
    _check(combine_loss_factors(index, a, b), index, expected)


def test_backward_fill():
    index = _times(0, 1, 2, 3)
    a = pd.Series([0.1, 0.3], index=_times(1, 3))
    b = pd.Series([0.2], index=_times(3))
    expected = [0.28,  # 1 - 0.9 * 0.8
                0.28,  # 1 - 0.9 * 0.8
                0.44,  # 1 - 0.7 * 0.8
                0.44]  # 1 - 0.7 * 0.8
    _check(combine_loss_factors(index, a, b, fill_method="bfill"),
           index, expected)


def test_nearest_fill():
    index = _times(1, 3)
    a = pd.Series([0.1, 0.3], index=_times(0, 4))
    b = pd.Series([0.2, 0.5], index=_times(0, 4))
    expected = [0.28,  # nearest is 00:00: 1 - 0.9 * 0.8
                0.65]  # nearest is 04:00: 1 - 0.7 * 0.5
    _check(combine_loss_factors(index, a, b, fill_method="nearest"),
           index, expected)


def test_result_uses_requested_subset_of_times():
    index = _times(0, 2)
    a = pd.Series([0.1, 0.9, 0.3], index=_times(0, 1, 2))
    b = pd.Series([0.2, 0.9, 0.5], index=_times(0, 1, 2))
    expected = [0.28,  # 1 - 0.9 * 0.8
                0.65]  # 1 - 0.7 * 0.5
    _check(combine_loss_factors(index, a, b), index, expected)


# LOOKS WRONG: the equation states L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining, so a single 10% loss would be reported as 0.9.

# NOT SETTLED: times in `index` that a loss series does not cover (e.g. before its first value with 'ffill'), should the result be NaN, or should that loss count as zero?
# NOT SETTLED: NaN values already present at timestamps in an input series, should `fill_method` fill them, should they stay NaN, or should they count as zero loss?
