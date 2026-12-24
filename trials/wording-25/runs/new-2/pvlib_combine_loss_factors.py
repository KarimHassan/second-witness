import numpy as np
import pandas as pd  # required to build the Series and DatetimeIndex inputs
import pytest

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod(1 - L_i), the compounding of loss
# fractions. The equation as printed in the docstring is flagged at the end.


def times(*hours):
    start = pd.Timestamp("2021-06-01 00:00")
    return pd.DatetimeIndex([start + pd.Timedelta(hours=h) for h in hours])


def series(hours, values):
    return pd.Series(values, index=times(*hours), dtype=float)


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = times(0, 1, 2)
    loss = series([0, 1, 2], [0.1, 0.25, 0.8])
    # 1 - (1 - L) = L
    check(combine_loss_factors(index, loss), index, [0.1, 0.25, 0.8])


def test_two_losses_compound():
    index = times(0, 1, 2)
    a = series([0, 1, 2], [0.1, 0.2, 0.3])
    b = series([0, 1, 2], [0.05, 0.1, 0.5])
    expected = [
        0.145,  # 1 - 0.90 * 0.95
        0.28,   # 1 - 0.80 * 0.90
        0.65,   # 1 - 0.70 * 0.50
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_compound():
    index = times(0)
    a = series([0], [0.1])
    b = series([0], [0.2])
    c = series([0], [0.5])
    # 1 - 0.9 * 0.8 * 0.5 = 0.64
    check(combine_loss_factors(index, a, b, c), index, [0.64])


def test_order_of_losses_does_not_matter():
    index = times(0, 1)
    a = series([0, 1], [0.1, 0.4])
    b = series([0, 1], [0.3, 0.2])
    # 1 - 0.9 * 0.7 = 0.37; 1 - 0.6 * 0.8 = 0.52
    check(combine_loss_factors(index, a, b), index, [0.37, 0.52])
    check(combine_loss_factors(index, b, a), index, [0.37, 0.52])


def test_zero_loss_has_no_effect():
    index = times(0, 1)
    a = series([0, 1], [0.15, 0.35])
    zero = series([0, 1], [0.0, 0.0])
    # 1 - (1 - L) * 1 = L
    check(combine_loss_factors(index, a, zero), index, [0.15, 0.35])


def test_total_loss_of_one_dominates():
    index = times(0, 1)
    a = series([0, 1], [1.0, 1.0])
    b = series([0, 1], [0.2, 0.7])
    # 1 - 0 * (1 - L) = 1
    check(combine_loss_factors(index, a, b), index, [1.0, 1.0])


def test_default_fill_is_forward_fill():
    index = times(0, 1, 2, 3, 4)
    loss = series([0, 2, 4], [0.1, 0.2, 0.3])
    # each time takes the latest sample at or before it
    check(combine_loss_factors(index, loss), index,
          [0.1, 0.1, 0.2, 0.2, 0.3])


@pytest.mark.parametrize("method, expected", [
    ("ffill", [0.1, 0.1, 0.2, 0.2]),    # previous sample
    ("bfill", [0.2, 0.2, 0.3, 0.3]),    # next sample
    ("nearest", [0.1, 0.2, 0.2, 0.3]),  # closest sample, no ties
])
def test_fill_methods(method, expected):
    index = times(0.5, 1.5, 2.5, 3.5)
    loss = series([0, 2, 4], [0.1, 0.2, 0.3])
    result = combine_loss_factors(index, loss, fill_method=method)
    check(result, index, expected)


def test_losses_with_different_indexes_are_each_filled():
    index = times(0, 1, 2, 3)
    a = series([0, 2], [0.1, 0.2])            # filled: .1 .1 .2 .2
    b = series([0, 1, 3], [0.3, 0.4, 0.5])    # filled: .3 .4 .4 .5
    expected = [
        0.37,  # 1 - 0.9 * 0.7
        0.46,  # 1 - 0.9 * 0.6
        0.52,  # 1 - 0.8 * 0.6
        0.60,  # 1 - 0.8 * 0.5
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_source_times_absent_from_target_still_fill_forward():
    index = times(1, 3)
    a = series([0, 2], [0.1, 0.2])  # filled: .1 .2
    b = series([0, 2], [0.3, 0.4])  # filled: .3 .4
    # 1 - 0.9 * 0.7 = 0.37; 1 - 0.8 * 0.6 = 0.52
    check(combine_loss_factors(index, a, b), index, [0.37, 0.52])


# LOOKS WRONG: the equation reads L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the remaining fraction prod(1 - L_i) rather than the total loss (the tests use the expected form).

# NOT SETTLED: target times with no sample to fill from (before the first under ffill, after the last under bfill), should the result be NaN or should that loss count as zero?
# NOT SETTLED: NaN values already present in an input Series, should fill_method fill them or should they propagate to the result?

# WORDING: "must each be a series" should be "must each be a Series".
