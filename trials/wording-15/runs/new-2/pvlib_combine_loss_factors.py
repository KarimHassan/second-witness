# pandas is imported only because the function's inputs must be a DatetimeIndex
# and Series. All numerical assertions use numpy.
#
# The printed equation, 1 - [1 - prod(1 - L_i)], reduces to prod(1 - L_i), which
# is the fraction remaining rather than the loss. With a single input it would
# return 1 - L instead of L. These tests use the compounded total loss,
# 1 - prod(1 - L_i).
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors


def _index(periods=4):
    return pd.date_range("2021-01-01 00:00", periods=periods, freq="60min")


def _check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = _index()
    loss = pd.Series([0.1, 0.2, 0.3, 0.4], index=index)
    # 1 - (1 - L) = L
    expected = [0.1, 0.2, 0.3, 0.4]
    _check(combine_loss_factors(index, loss), index, expected)


def test_two_losses_are_compounded():
    index = _index()
    first = pd.Series([0.1, 0.2, 0.3, 0.4], index=index)
    second = pd.Series([0.5, 0.5, 0.1, 0.25], index=index)
    expected = [
        0.55,  # 1 - 0.9 * 0.5  = 0.55
        0.60,  # 1 - 0.8 * 0.5  = 0.60
        0.37,  # 1 - 0.7 * 0.9  = 0.37
        0.55,  # 1 - 0.6 * 0.75 = 0.55
    ]
    _check(combine_loss_factors(index, first, second), index, expected)


def test_three_losses_are_compounded():
    index = _index(2)
    a = pd.Series([0.1, 0.2], index=index)
    b = pd.Series([0.2, 0.3], index=index)
    c = pd.Series([0.3, 0.4], index=index)
    expected = [
        0.496,  # 1 - 0.9 * 0.8 * 0.7 = 1 - 0.504
        0.664,  # 1 - 0.8 * 0.7 * 0.6 = 1 - 0.336
    ]
    _check(combine_loss_factors(index, a, b, c), index, expected)


def test_order_of_losses_does_not_matter():
    index = _index(2)
    a = pd.Series([0.1, 0.2], index=index)
    b = pd.Series([0.2, 0.3], index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8 = 0.28
        0.44,  # 1 - 0.8 * 0.7 = 0.44
    ]
    _check(combine_loss_factors(index, a, b), index, expected)
    _check(combine_loss_factors(index, b, a), index, expected)


def test_total_loss_of_one_dominates():
    index = _index(2)
    a = pd.Series([1.0, 1.0], index=index)
    b = pd.Series([0.2, 0.7], index=index)
    # 1 - 0 * (1 - b) = 1
    _check(combine_loss_factors(index, a, b), index, [1.0, 1.0])


def test_default_fill_is_forward():
    index = _index()
    sparse = pd.Series([0.1, 0.3], index=index[[0, 2]])
    full = pd.Series([0.2, 0.2, 0.2, 0.2], index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8 = 0.28
        0.28,  # 0.1 carried forward
        0.44,  # 1 - 0.7 * 0.8 = 0.44
        0.44,  # 0.3 carried forward
    ]
    _check(combine_loss_factors(index, sparse, full), index, expected)


def test_backward_fill():
    index = _index()
    sparse = pd.Series([0.1, 0.3], index=index[[1, 3]])
    full = pd.Series([0.2, 0.2, 0.2, 0.2], index=index)
    expected = [
        0.28,  # 0.1 carried backward: 1 - 0.9 * 0.8
        0.28,  # 1 - 0.9 * 0.8
        0.44,  # 0.3 carried backward: 1 - 0.7 * 0.8
        0.44,  # 1 - 0.7 * 0.8
    ]
    result = combine_loss_factors(index, sparse, full, fill_method="bfill")
    _check(result, index, expected)


def test_nearest_fill():
    index = _index(5)
    sparse = pd.Series([0.1, 0.3], index=index[[0, 3]])
    full = pd.Series([0.2] * 5, index=index)
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.28,  # 01:00 is nearest to 00:00: 1 - 0.9 * 0.8
        0.44,  # 02:00 is nearest to 03:00: 1 - 0.7 * 0.8
        0.44,  # 1 - 0.7 * 0.8
        0.44,  # 04:00 is nearest to 03:00: 1 - 0.7 * 0.8
    ]
    result = combine_loss_factors(index, sparse, full, fill_method="nearest")
    _check(result, index, expected)


def test_result_uses_requested_index_when_inputs_are_longer():
    long_index = _index(6)
    index = long_index[[1, 3, 5]]
    loss = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], index=long_index)
    # single loss, so the values at 01:00, 03:00, 05:00 are returned
    _check(combine_loss_factors(index, loss), index, [0.1, 0.3, 0.5])


# LOOKS WRONG: the equation is L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining (a single 0.1 loss would give 0.9 instead of 0.1).

# NOT SETTLED: an input timestamp that falls between index points can be carried to the next index point or discarded by exact reindexing before filling; should fill_method use off-index samples?
# NOT SETTLED: index times that the fill method cannot reach (e.g. before a series' first sample with 'ffill') could give NaN or be treated as zero loss; which is intended?
