import numpy as np
import pandas as pd  # required: the function only accepts pandas objects
import pytest

from pvlib.pvsystem import combine_loss_factors

# The expected values use L_total = 1 - prod(1 - L_i).
# The equation as printed reduces to prod(1 - L_i), which is the fraction
# remaining rather than the loss (see the note at the end of the file).


def _times(*clock):
    return pd.DatetimeIndex([f"2024-06-01 {t}" for t in clock])


def _series(values, *clock):
    return pd.Series(values, index=_times(*clock), dtype=float)


def _check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_two_constant_losses():
    index = _times("00:00", "01:00")
    a = _series([0.1, 0.1], "00:00", "01:00")
    b = _series([0.2, 0.2], "00:00", "01:00")
    # 1 - 0.9 * 0.8 = 0.28
    _check(combine_loss_factors(index, a, b), index, [0.28, 0.28])


def test_three_losses():
    index = _times("00:00")
    losses = [_series([x], "00:00") for x in (0.1, 0.2, 0.3)]
    # 1 - 0.9 * 0.8 * 0.7 = 1 - 0.504 = 0.496
    _check(combine_loss_factors(index, *losses), index, [0.496])


def test_time_varying_losses_are_combined_elementwise():
    clock = ("00:00", "01:00", "02:00")
    index = _times(*clock)
    a = _series([0.0, 0.1, 0.5], *clock)
    b = _series([0.2, 0.0, 0.5], *clock)
    # 1 - 1.0 * 0.8 = 0.2
    # 1 - 0.9 * 1.0 = 0.1
    # 1 - 0.5 * 0.5 = 0.75
    _check(combine_loss_factors(index, a, b), index, [0.2, 0.1, 0.75])


def test_single_loss_is_returned_unchanged():
    clock = ("00:00", "01:00", "02:00")
    index = _times(*clock)
    a = _series([0.05, 0.25, 0.8], *clock)
    # 1 - (1 - L) = L
    _check(combine_loss_factors(index, a), index, [0.05, 0.25, 0.8])


def test_no_loss_inputs_give_no_total_loss():
    index = _times("00:00")
    a = _series([0.0], "00:00")
    b = _series([0.0], "00:00")
    # 1 - 1 * 1 = 0
    _check(combine_loss_factors(index, a, b), index, [0.0])


def test_one_complete_loss_gives_complete_total_loss():
    index = _times("00:00")
    a = _series([1.0], "00:00")
    b = _series([0.3], "00:00")
    # 1 - 0 * 0.7 = 1
    _check(combine_loss_factors(index, a, b), index, [1.0])


def test_order_of_losses_does_not_matter():
    index = _times("00:00")
    a = _series([0.15], "00:00")
    b = _series([0.4], "00:00")
    # 1 - 0.85 * 0.6 = 0.49
    _check(combine_loss_factors(index, a, b), index, [0.49])
    _check(combine_loss_factors(index, b, a), index, [0.49])


def test_default_fill_is_forward_fill():
    index = _times("00:00", "01:00", "02:00", "03:00", "04:00")
    a = _series([0.1, 0.3, 0.5], "00:00", "02:00", "04:00")
    # each target time takes the last value at or before it
    _check(combine_loss_factors(index, a), index, [0.1, 0.1, 0.3, 0.3, 0.5])


def test_backward_fill():
    index = _times("00:00", "01:00", "02:00", "03:00", "04:00")
    a = _series([0.1, 0.3, 0.5], "00:00", "02:00", "04:00")
    # each target time takes the next value at or after it
    result = combine_loss_factors(index, a, fill_method="bfill")
    _check(result, index, [0.1, 0.3, 0.3, 0.5, 0.5])


def test_nearest_fill():
    index = _times("00:00", "00:30", "01:30", "02:30", "03:30", "04:00")
    a = _series([0.1, 0.3, 0.5], "00:00", "02:00", "04:00")
    # nearest source times: 00, 00, 02, 02, 04, 04
    result = combine_loss_factors(index, a, fill_method="nearest")
    _check(result, index, [0.1, 0.1, 0.3, 0.3, 0.5, 0.5])


def test_target_index_need_not_contain_source_times():
    index = _times("01:00", "03:00")
    a = _series([0.1, 0.3], "00:00", "02:00")
    # forward fill: 01:00 takes 00:00, 03:00 takes 02:00
    _check(combine_loss_factors(index, a), index, [0.1, 0.3])


def test_forward_fill_with_different_source_indexes():
    index = _times("00:00", "01:00", "02:00", "03:00")
    a = _series([0.1, 0.3], "00:00", "02:00")
    b = _series([0.2, 0.4, 0.5], "00:00", "01:00", "03:00")
    # a filled: 0.1, 0.1, 0.3, 0.3
    # b filled: 0.2, 0.4, 0.4, 0.5
    # 1 - 0.9 * 0.8 = 0.28
    # 1 - 0.9 * 0.6 = 0.46
    # 1 - 0.7 * 0.6 = 0.58
    # 1 - 0.7 * 0.5 = 0.65
    _check(combine_loss_factors(index, a, b), index, [0.28, 0.46, 0.58, 0.65])


def test_backward_fill_with_different_source_indexes():
    index = _times("00:00", "01:00", "02:00", "03:00")
    a = _series([0.1, 0.3], "01:00", "03:00")
    b = _series([0.2, 0.4], "02:00", "03:00")
    # a filled: 0.1, 0.1, 0.3, 0.3
    # b filled: 0.2, 0.2, 0.2, 0.4
    # 1 - 0.9 * 0.8 = 0.28
    # 1 - 0.9 * 0.8 = 0.28
    # 1 - 0.7 * 0.8 = 0.44
    # 1 - 0.7 * 0.6 = 0.58
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    _check(result, index, [0.28, 0.28, 0.44, 0.58])


# LOOKS WRONG: the equation L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining and gives a total loss of 1 when every loss is 0.
# LOOKS WRONG: the task says the documentation cites the source paper, I would expect a reference in the docstring, but the text shown has none, so the equation could not be checked against a source.

# NOT SETTLED: target times with no source value in the fill direction (e.g. before a series starts under 'ffill'), should the total be NaN or should that series count as zero loss?
# NOT SETTLED: a source series finer than `index` is said to be "resampled", should its values be sampled at the target times or aggregated (e.g. averaged) over each target interval?
