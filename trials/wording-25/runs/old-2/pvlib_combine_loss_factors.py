# Expected values use L_total = 1 - prod_i(1 - L_i).
# The equation as printed, 1 - [1 - prod(1 - L_i)], reduces to prod(1 - L_i),
# which is the fraction remaining, not the "total loss" the text describes.
# pandas is imported because the function only accepts Series with a
# DatetimeIndex, so numpy and pytest alone cannot build its inputs.

import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors


def _times(*clock):
    return pd.DatetimeIndex([f"2021-06-01 {c}" for c in clock])


def _check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(dtype=float), expected,
                               rtol=0, atol=1e-12)


def test_two_losses_are_compounded():
    index = _times("00:00", "01:00", "02:00")
    a = pd.Series([0.1, 0.2, 0.0], index=index)
    b = pd.Series([0.5, 0.25, 0.3], index=index)
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.40,  # 1 - 0.8 * 0.75
        0.30,  # 1 - 1.0 * 0.7
    ]
    _check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_are_compounded():
    index = _times("00:00", "01:00")
    a = pd.Series([0.1, 0.05], index=index)
    b = pd.Series([0.2, 0.05], index=index)
    c = pd.Series([0.3, 0.05], index=index)
    expected = [
        0.496,     # 1 - 0.9 * 0.8 * 0.7
        0.142625,  # 1 - 0.95 ** 3 = 1 - 0.857375
    ]
    _check(combine_loss_factors(index, a, b, c), index, expected)


def test_single_loss_is_unchanged():
    index = _times("00:00", "01:00", "02:00")
    a = pd.Series([0.1, 0.25, 0.8], index=index)
    expected = [0.1, 0.25, 0.8]  # 1 - (1 - L) = L
    _check(combine_loss_factors(index, a), index, expected)


def test_zero_loss_is_neutral():
    index = _times("00:00", "01:00")
    a = pd.Series([0.15, 0.35], index=index)
    zero = pd.Series([0.0, 0.0], index=index)
    expected = [0.15, 0.35]  # 1 - (1 - L) * 1 = L
    _check(combine_loss_factors(index, a, zero), index, expected)


def test_total_loss_of_one_dominates():
    index = _times("00:00", "01:00")
    a = pd.Series([1.0, 1.0], index=index)
    b = pd.Series([0.2, 0.7], index=index)
    expected = [1.0, 1.0]  # 1 - 0 * (1 - L) = 1
    _check(combine_loss_factors(index, a, b), index, expected)


def test_order_of_losses_does_not_matter():
    index = _times("00:00", "01:00")
    a = pd.Series([0.1, 0.4], index=index)
    b = pd.Series([0.3, 0.2], index=index)
    expected = [
        0.37,  # 1 - 0.9 * 0.7
        0.52,  # 1 - 0.6 * 0.8
    ]
    _check(combine_loss_factors(index, a, b), index, expected)
    _check(combine_loss_factors(index, b, a), index, expected)


def test_default_fill_is_forward():
    index = _times("00:00", "01:00", "02:00", "03:00", "04:00")
    a = pd.Series([0.1, 0.2, 0.3], index=_times("00:00", "02:00", "04:00"))
    b = pd.Series(0.5, index=index)
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.55,  # 1 - 0.9 * 0.5
        0.60,  # 1 - 0.8 * 0.5
        0.60,  # 1 - 0.8 * 0.5
        0.65,  # 1 - 0.7 * 0.5
    ]
    _check(combine_loss_factors(index, a, b), index, expected)


@pytest.mark.parametrize("method, expected", [
    # a on target: [0.1, 0.1, 0.2, 0.2, 0.3]; each is 1 - (1 - a) * 0.5
    ("ffill", [0.55, 0.55, 0.60, 0.60, 0.65]),
    # a on target: [0.1, 0.2, 0.2, 0.3, 0.3]; each is 1 - (1 - a) * 0.5
    ("bfill", [0.55, 0.60, 0.60, 0.65, 0.65]),
])
def test_explicit_forward_and_backward_fill(method, expected):
    index = _times("00:00", "01:00", "02:00", "03:00", "04:00")
    a = pd.Series([0.1, 0.2, 0.3], index=_times("00:00", "02:00", "04:00"))
    b = pd.Series(0.5, index=index)
    result = combine_loss_factors(index, a, b, fill_method=method)
    _check(result, index, expected)


def test_nearest_fill():
    index = _times("00:00", "00:30", "01:30", "02:30", "03:30", "04:00")
    a = pd.Series([0.1, 0.2, 0.3], index=_times("00:00", "02:00", "04:00"))
    b = pd.Series(0.5, index=index)
    # a on target: [0.1, 0.1, 0.2, 0.2, 0.3, 0.3]; no ties
    expected = [
        0.55,  # 1 - 0.9 * 0.5
        0.55,  # 1 - 0.9 * 0.5
        0.60,  # 1 - 0.8 * 0.5
        0.60,  # 1 - 0.8 * 0.5
        0.65,  # 1 - 0.7 * 0.5
        0.65,  # 1 - 0.7 * 0.5
    ]
    result = combine_loss_factors(index, a, b, fill_method="nearest")
    _check(result, index, expected)


def test_source_times_off_the_target_grid():
    index = _times("00:00", "01:00", "02:00")
    a = pd.Series([0.1, 0.4], index=_times("00:00", "01:30"))
    expected = [
        0.1,  # value from 00:00
        0.1,  # value from 00:00 carried forward
        0.4,  # value from 01:30 carried forward
    ]
    _check(combine_loss_factors(index, a), index, expected)


# LOOKS WRONG: the equation is L_total = 1 - [1 - Pi(1 - L_i)], I would expect L_total = 1 - Pi(1 - L_i), because the printed form gives the remaining fraction and turns a single 10% loss into 90%.
# LOOKS WRONG: the request says the documentation cites the source paper, I would expect a reference there, but none appears, so the method could only be checked against the docstring's own text.

# NOT SETTLED: a target time with no fill value (e.g. before a loss's first sample under ffill), should the total there be NaN or treat that loss as zero?
# NOT SETTLED: when a loss series is finer than the target index, should "resampled" mean picking a sample by fill_method or aggregating over each target interval?
