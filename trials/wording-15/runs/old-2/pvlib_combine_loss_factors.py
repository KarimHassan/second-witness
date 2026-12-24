import numpy as np
import pandas as pd  # required: the function's inputs are Series with a DatetimeIndex
import pytest

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod_i(1 - L_i). The documented formula
# reduces to prod_i(1 - L_i), which is the remaining fraction rather than the
# total loss (see the note at the end).


def _times(*hours):
    return pd.DatetimeIndex(
        [pd.Timestamp("2021-06-01") + pd.Timedelta(hours=h) for h in hours]
    )


def _series(values, hours):
    return pd.Series(values, index=_times(*hours), dtype=float)


def _check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = _times(0, 1, 2)
    loss = _series([0.1, 0.25, 0.4], [0, 1, 2])
    result = combine_loss_factors(index, loss)
    # 1 - (1 - L) = L
    _check(result, index, [0.1, 0.25, 0.4])


def test_two_losses_are_compounded():
    index = _times(0, 1)
    a = _series([0.1, 0.3], [0, 1])
    b = _series([0.2, 0.4], [0, 1])
    result = combine_loss_factors(index, a, b)
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.6 = 0.58
    _check(result, index, [0.28, 0.58])


def test_three_losses_are_compounded():
    index = _times(0)
    a = _series([0.1], [0])
    b = _series([0.2], [0])
    c = _series([0.5], [0])
    result = combine_loss_factors(index, a, b, c)
    # 1 - 0.9*0.8*0.5 = 1 - 0.36 = 0.64
    _check(result, index, [0.64])


def test_zero_loss_does_not_change_total():
    index = _times(0, 1)
    a = _series([0.15, 0.35], [0, 1])
    zero = _series([0.0, 0.0], [0, 1])
    result = combine_loss_factors(index, a, zero)
    # 1 - 0.85*1 = 0.15; 1 - 0.65*1 = 0.35
    _check(result, index, [0.15, 0.35])


def test_complete_loss_gives_total_loss_of_one():
    index = _times(0)
    a = _series([1.0], [0])
    b = _series([0.2], [0])
    result = combine_loss_factors(index, a, b)
    # 1 - 0*0.8 = 1
    _check(result, index, [1.0])


def test_order_of_losses_does_not_matter():
    index = _times(0, 1)
    a = _series([0.1, 0.3], [0, 1])
    b = _series([0.2, 0.4], [0, 1])
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.6 = 0.58
    _check(combine_loss_factors(index, a, b), index, [0.28, 0.58])
    _check(combine_loss_factors(index, b, a), index, [0.28, 0.58])


def test_default_fill_method_is_forward_fill():
    index = _times(0, 1, 2, 3)
    loss = _series([0.1, 0.3], [0, 2])
    result = combine_loss_factors(index, loss)
    # hour 1 takes hour 0; hour 3 takes hour 2
    _check(result, index, [0.1, 0.1, 0.3, 0.3])


def test_backward_fill():
    index = _times(0, 1, 2, 3)
    loss = _series([0.1, 0.3], [1, 3])
    result = combine_loss_factors(index, loss, fill_method="bfill")
    # hour 0 takes hour 1; hour 2 takes hour 3
    _check(result, index, [0.1, 0.1, 0.3, 0.3])


def test_nearest_fill():
    index = _times(0, 1, 3, 4)
    loss = _series([0.1, 0.3], [0, 4])
    result = combine_loss_factors(index, loss, fill_method="nearest")
    # hour 1 is nearest to hour 0; hour 3 is nearest to hour 4
    _check(result, index, [0.1, 0.1, 0.3, 0.3])


@pytest.mark.parametrize(
    "fill_method, expected",
    [
        # a = [.1, .1, .3, .3], b = [.2, .4, .4, .5]
        # 1-.9*.8=.28; 1-.9*.6=.46; 1-.7*.6=.58; 1-.7*.5=.65
        ("ffill", [0.28, 0.46, 0.58, 0.65]),
        # a = [.1, .3, .3, .6], b = [.2, .4, .5, .5]
        # 1-.9*.8=.28; 1-.7*.6=.58; 1-.7*.5=.65; 1-.4*.5=.80
        ("bfill", [0.28, 0.58, 0.65, 0.80]),
    ],
)
def test_each_loss_is_filled_from_its_own_timestamps(fill_method, expected):
    index = _times(0, 1, 2, 3)
    if fill_method == "ffill":
        a = _series([0.1, 0.3], [0, 2])
        b = _series([0.2, 0.4, 0.5], [0, 1, 3])
    else:
        a = _series([0.1, 0.3, 0.6], [0, 2, 3])
        b = _series([0.2, 0.4, 0.5], [0, 1, 3])
    result = combine_loss_factors(index, a, b, fill_method=fill_method)
    _check(result, index, expected)


def test_result_uses_requested_index_when_coarser_than_input():
    index = _times(0, 2)
    a = _series([0.1, 0.9, 0.3], [0, 1, 2])
    b = _series([0.2, 0.9, 0.4], [0, 1, 2])
    result = combine_loss_factors(index, a, b)
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.6 = 0.58
    _check(result, index, [0.28, 0.58])


# LOOKS WRONG: the equation L_total = 1 - [1 - prod(1 - L_i)], expected L_total = 1 - prod(1 - L_i), because the stated form reduces to the remaining fraction (a single 10% loss would give 0.9).
# LOOKS WRONG: the request says the documentation cites the source paper, expected a reference in the docstring, but none appears, so the equation cannot be checked against a named source.

# NOT SETTLED: a requested time that fill_method cannot fill (e.g. before a series starts with 'ffill'), should the total there be NaN or treat that loss as zero?
