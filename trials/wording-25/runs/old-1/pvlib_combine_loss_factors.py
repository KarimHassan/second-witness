import numpy as np
import pytest
# pandas is needed because the documented inputs are Series with a DatetimeIndex.
import pandas as pd

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod(1 - L_i). The equation as printed
# reduces to prod(1 - L_i), the remaining fraction rather than the loss
# (see the note at the end of the file).


def _times(*hhmm):
    return pd.DatetimeIndex([f"2021-06-01 {t}" for t in hhmm])


def _check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(dtype=float), expected,
                               rtol=0, atol=1e-12)


def test_two_losses_compound():
    index = _times("00:00", "01:00", "02:00")
    a = pd.Series([0.10, 0.20, 0.30], index=index)
    b = pd.Series([0.05, 0.50, 0.40], index=index)
    expected = [
        0.145,  # 1 - 0.90 * 0.95 = 1 - 0.855
        0.60,   # 1 - 0.80 * 0.50 = 1 - 0.40
        0.58,   # 1 - 0.70 * 0.60 = 1 - 0.42
    ]
    _check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_compound():
    index = _times("00:00", "01:00")
    a = pd.Series([0.10, 0.50], index=index)
    b = pd.Series([0.20, 0.50], index=index)
    c = pd.Series([0.30, 0.50], index=index)
    expected = [
        0.496,  # 1 - 0.9 * 0.8 * 0.7 = 1 - 0.504
        0.875,  # 1 - 0.5 * 0.5 * 0.5 = 1 - 0.125
    ]
    _check(combine_loss_factors(index, a, b, c), index, expected)


def test_single_loss_is_unchanged():
    index = _times("00:00", "01:00")
    a = pd.Series([0.10, 0.25], index=index)
    # 1 - (1 - 0.10) = 0.10; 1 - (1 - 0.25) = 0.25
    _check(combine_loss_factors(index, a), index, [0.10, 0.25])


def test_zero_loss_does_not_change_other_loss():
    index = _times("00:00", "01:00")
    a = pd.Series([0.0, 0.0], index=index)
    b = pd.Series([0.0, 0.3], index=index)
    # 1 - 1.0 * 1.0 = 0.0; 1 - 1.0 * 0.7 = 0.3
    _check(combine_loss_factors(index, a, b), index, [0.0, 0.3])


def test_total_loss_dominates():
    index = _times("00:00")
    a = pd.Series([1.0], index=index)
    b = pd.Series([0.3], index=index)
    # 1 - 0.0 * 0.7 = 1.0
    _check(combine_loss_factors(index, a, b), index, [1.0])


def test_order_of_losses_does_not_matter():
    index = _times("00:00", "01:00")
    a = pd.Series([0.1, 0.2], index=index)
    b = pd.Series([0.3, 0.4], index=index)
    # 1 - 0.9 * 0.7 = 0.37; 1 - 0.8 * 0.6 = 0.52
    _check(combine_loss_factors(index, a, b), index, [0.37, 0.52])
    _check(combine_loss_factors(index, b, a), index, [0.37, 0.52])


def test_default_fill_is_forward():
    index = _times("00:00", "01:00", "02:00", "03:00")
    a = pd.Series([0.1, 0.2], index=_times("00:00", "02:00"))
    b = pd.Series([0.5, 0.5, 0.5, 0.5], index=index)
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.55,  # a held at 0.1: 1 - 0.9 * 0.5
        0.60,  # 1 - 0.8 * 0.5
        0.60,  # a held at 0.2: 1 - 0.8 * 0.5
    ]
    _check(combine_loss_factors(index, a, b), index, expected)


def test_forward_fill_from_offset_timestamps():
    index = _times("00:30", "01:30", "02:30")
    a = pd.Series([0.1, 0.2], index=_times("00:00", "02:00"))
    b = pd.Series([0.5], index=_times("00:00"))
    # 1 - 0.9 * 0.5 = 0.55; 0.55; 1 - 0.8 * 0.5 = 0.60
    _check(combine_loss_factors(index, a, b), index, [0.55, 0.55, 0.60])


def test_backward_fill():
    index = _times("00:00", "01:00", "02:00")
    a = pd.Series([0.1, 0.2], index=_times("00:00", "02:00"))
    b = pd.Series([0.5], index=_times("02:00"))
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.60,  # a takes 02:00 value: 1 - 0.8 * 0.5
        0.60,  # 1 - 0.8 * 0.5
    ]
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    _check(result, index, expected)


def test_nearest_fill():
    index = _times("00:00", "00:30", "02:30", "03:00")
    a = pd.Series([0.1, 0.2], index=_times("00:00", "03:00"))
    b = pd.Series([0.5, 0.5], index=_times("00:00", "03:00"))
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.55,  # 00:30 is nearest 00:00: 1 - 0.9 * 0.5
        0.60,  # 02:30 is nearest 03:00: 1 - 0.8 * 0.5
        0.60,  # 1 - 0.8 * 0.5
    ]
    result = combine_loss_factors(index, a, b, fill_method="nearest")
    _check(result, index, expected)


# LOOKS WRONG: the equation is L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining and gives a total loss of 1 when every loss is 0.
# LOOKS WRONG: the documentation is said to cite the source paper, I would expect a reference in it, but none appears in the text provided.

# NOT SETTLED: target times with no value in the fill direction (e.g. before a series starts under ffill), should the total there be NaN or treat that loss as zero?
# NOT SETTLED: "resampled" onto a coarser index could mean sampling at each target time or aggregating over each interval, which is intended?
