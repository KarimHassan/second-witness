# pandas is imported only because the function requires Series with a DatetimeIndex.
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors


def _times(*hours):
    return pd.DatetimeIndex(
        [pd.Timestamp("2020-01-01") + pd.Timedelta(hours=h) for h in hours]
    )


def _series(values, hours):
    return pd.Series(values, index=_times(*hours), dtype=float)


def _check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = _times(0, 1)
    loss = _series([0.1, 0.25], [0, 1])
    # 1 - (1 - 0.1) = 0.1; 1 - (1 - 0.25) = 0.25
    _check(combine_loss_factors(index, loss), index, [0.1, 0.25])


def test_two_losses_are_compounded():
    index = _times(0, 1)
    a = _series([0.1, 0.5], [0, 1])
    b = _series([0.2, 0.05], [0, 1])
    # 1 - 0.9*0.8 = 0.28; 1 - 0.5*0.95 = 0.525
    _check(combine_loss_factors(index, a, b), index, [0.28, 0.525])


def test_three_losses_are_compounded():
    index = _times(0)
    a = _series([0.1], [0])
    b = _series([0.2], [0])
    c = _series([0.3], [0])
    # 1 - 0.9*0.8*0.7 = 1 - 0.504 = 0.496
    _check(combine_loss_factors(index, a, b, c), index, [0.496])


def test_zero_loss_does_not_change_total():
    index = _times(0, 1)
    a = _series([0.3, 0.4], [0, 1])
    b = _series([0.0, 0.0], [0, 1])
    # 1 - 0.7*1 = 0.3; 1 - 0.6*1 = 0.4
    _check(combine_loss_factors(index, a, b), index, [0.3, 0.4])


def test_complete_loss_gives_total_of_one():
    index = _times(0)
    a = _series([1.0], [0])
    b = _series([0.2], [0])
    # 1 - 0*0.8 = 1
    _check(combine_loss_factors(index, a, b), index, [1.0])


def test_default_fill_is_forward_fill():
    index = _times(0, 1, 2, 3)
    a = _series([0.1, 0.3], [0, 2])
    b = _series([0.2, 0.4], [0, 2])
    # hours 0, 1: 1 - 0.9*0.8 = 0.28; hours 2, 3: 1 - 0.7*0.6 = 0.58
    _check(combine_loss_factors(index, a, b), index, [0.28, 0.28, 0.58, 0.58])


def test_backward_fill():
    index = _times(0, 1, 2)
    a = _series([0.1, 0.3], [0, 2])
    b = _series([0.2, 0.4], [0, 2])
    # hour 0: 1 - 0.9*0.8 = 0.28; hours 1, 2: 1 - 0.7*0.6 = 0.58
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    _check(result, index, [0.28, 0.58, 0.58])


def test_nearest_fill():
    index = _times(0, 1, 3, 4)
    a = _series([0.1, 0.3], [0, 4])
    b = _series([0.2, 0.4], [0, 4])
    # hours 0, 1: 1 - 0.9*0.8 = 0.28; hours 3, 4: 1 - 0.7*0.6 = 0.58
    result = combine_loss_factors(index, a, b, fill_method="nearest")
    _check(result, index, [0.28, 0.28, 0.58, 0.58])


def test_each_loss_is_filled_when_timestamps_differ():
    index = _times(0, 1, 2, 3)
    a = _series([0.1, 0.3], [0, 2])
    b = _series([0.2, 0.4], [0, 1])
    # hour 0: a=0.1, b=0.2: 1 - 0.9*0.8 = 0.28
    # hour 1: a=0.1, b=0.4: 1 - 0.9*0.6 = 0.46
    # hours 2, 3: a=0.3, b=0.4: 1 - 0.7*0.6 = 0.58
    _check(combine_loss_factors(index, a, b), index, [0.28, 0.46, 0.58, 0.58])


def test_result_is_restricted_to_requested_index():
    index = _times(1, 3)
    a = _series([0.1, 0.2, 0.3, 0.4], [0, 1, 2, 3])
    b = _series([0.5, 0.5, 0.5, 0.5], [0, 1, 2, 3])
    # hour 1: 1 - 0.8*0.5 = 0.6; hour 3: 1 - 0.6*0.5 = 0.7
    _check(combine_loss_factors(index, a, b), index, [0.6, 0.7])


def test_unsupported_shape_of_order_does_not_matter():
    index = _times(0, 1)
    a = _series([0.1, 0.2], [0, 1])
    b = _series([0.3, 0.4], [0, 1])
    # 1 - 0.9*0.7 = 0.37; 1 - 0.8*0.6 = 0.52
    _check(combine_loss_factors(index, a, b), index, [0.37, 0.52])
    _check(combine_loss_factors(index, b, a), index, [0.37, 0.52])


# LOOKS WRONG: the equation states L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the stated form reduces to the fraction remaining rather than the total loss (losses of 0.1 and 0.2 give 0.72 instead of 0.28).

# NOT SETTLED: the value at requested times that the fill method cannot reach (for example, before a series' first sample with 'ffill'); should the result be NaN, or should that loss be treated as zero?
