import numpy as np
# pandas is needed because the function only accepts Series with a DatetimeIndex.
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors

# The expected values use L_total = 1 - prod(1 - L_i). The equation as printed
# reduces to prod(1 - L_i), which is the fraction remaining, not the total loss
# that the text describes (see the note at the end).


def times(*hours):
    start = np.datetime64("2021-06-01T00:00:00", "ns")
    return pd.DatetimeIndex([start + np.timedelta64(int(h * 60), "m") for h in hours])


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
    a = series([0, 1], [0.1, 0.5])
    b = series([0, 1], [0.2, 0.5])
    # 1 - 0.9*0.8 = 0.28; 1 - 0.5*0.5 = 0.75
    check(combine_loss_factors(index, a, b), index, [0.28, 0.75])


def test_three_losses_are_compounded():
    index = times(0)
    a = series([0], [0.1])
    b = series([0], [0.2])
    c = series([0], [0.3])
    # 1 - 0.9*0.8*0.7 = 1 - 0.504 = 0.496
    check(combine_loss_factors(index, a, b, c), index, [0.496])


def test_order_of_losses_does_not_matter():
    index = times(0)
    a = series([0], [0.15])
    b = series([0], [0.35])
    # 1 - 0.85*0.65 = 1 - 0.5525 = 0.4475
    check(combine_loss_factors(index, a, b), index, [0.4475])
    check(combine_loss_factors(index, b, a), index, [0.4475])


def test_zero_loss_does_not_change_other_loss():
    index = times(0, 1)
    a = series([0, 1], [0.0, 0.0])
    b = series([0, 1], [0.3, 0.6])
    # 1 - 1.0*0.7 = 0.3; 1 - 1.0*0.4 = 0.6
    check(combine_loss_factors(index, a, b), index, [0.3, 0.6])


def test_total_loss_of_one_dominates():
    index = times(0)
    a = series([0], [1.0])
    b = series([0], [0.2])
    # 1 - 0.0*0.8 = 1.0
    check(combine_loss_factors(index, a, b), index, [1.0])


def test_default_fill_is_forward():
    index = times(0, 1, 2, 3)
    loss = series([0, 2], [0.1, 0.3])
    # hour 1 takes hour 0; hour 3 takes hour 2
    check(combine_loss_factors(index, loss), index, [0.1, 0.1, 0.3, 0.3])


def test_backward_fill():
    index = times(0, 1, 2, 3)
    loss = series([1, 3], [0.1, 0.3])
    # hour 0 takes hour 1; hour 2 takes hour 3
    check(combine_loss_factors(index, loss, fill_method="bfill"),
          index, [0.1, 0.1, 0.3, 0.3])


def test_nearest_fill():
    index = times(0, 1, 2, 3)
    loss = series([0, 3], [0.1, 0.3])
    # hour 1 is nearest hour 0; hour 2 is nearest hour 3
    check(combine_loss_factors(index, loss, fill_method="nearest"),
          index, [0.1, 0.1, 0.3, 0.3])


def test_series_with_different_indexes_are_each_filled():
    index = times(1, 2, 3)
    a = series([0, 2], [0.1, 0.3])
    b = series([1, 3], [0.2, 0.4])
    # hour 1: 1 - 0.9*0.8 = 0.28
    # hour 2: 1 - 0.7*0.8 = 0.44
    # hour 3: 1 - 0.7*0.6 = 0.58
    check(combine_loss_factors(index, a, b), index, [0.28, 0.44, 0.58])


def test_forward_fill_uses_samples_between_target_times():
    index = times(1, 2)
    loss = series([0, 0.5, 1.5], [0.1, 0.2, 0.3])
    # latest sample at or before hour 1 is 0.2; before hour 2 is 0.3
    check(combine_loss_factors(index, loss), index, [0.2, 0.3])


def test_coarser_target_index_selects_samples():
    index = times(0, 2)
    loss = series([0, 1, 2, 3], [0.1, 0.9, 0.3, 0.9])
    # exact timestamps exist, so take hour 0 and hour 2 without averaging
    check(combine_loss_factors(index, loss), index, [0.1, 0.3])


def test_inputs_are_not_modified():
    index = times(0, 1)
    loss = series([0], [0.2])
    original = loss.copy()
    combine_loss_factors(index, loss)
    assert loss.index.equals(original.index)
    np.testing.assert_array_equal(loss.to_numpy(), original.to_numpy())


# LOOKS WRONG: the equation is L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the remaining fraction and would turn a single 10% loss into 90%.
# LOOKS WRONG: the task says the documentation cites the paper the equation comes from, I would expect a reference in the docstring, but none is given, so the equation cannot be checked against a source.

# NOT SETTLED: target times the fill method cannot reach (e.g. before a series' first sample with 'ffill'), should the result there be NaN, or should that loss count as zero?
# NOT SETTLED: NaN values already present in an input series at target timestamps, should fill_method fill them as "holes" or should they stay NaN in the result?
