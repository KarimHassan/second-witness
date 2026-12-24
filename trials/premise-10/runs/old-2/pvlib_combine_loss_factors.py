import numpy as np
import pytest

from pvlib.pvsystem import combine_loss_factors


def times(*hours):
    base = np.datetime64("2024-01-01T00:00", "ns")
    return np.array([base + np.timedelta64(h, "h") for h in hours])


def series(hours, values):
    # pandas is reached through the function's own dependency on it, since
    # this file imports only pytest and numpy directly
    pd = pytest.importorskip("pandas")
    return pd.Series(values, index=pd.DatetimeIndex(times(*hours)), dtype=float)


def index(*hours):
    pd = pytest.importorskip("pandas")
    return pd.DatetimeIndex(times(*hours))


def check(result, idx, expected):
    assert result.index.equals(idx)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_two_losses_compound():
    idx = index(0, 1)
    a = series([0, 1], [0.1, 0.3])
    b = series([0, 1], [0.2, 0.4])
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.6 = 0.58
    check(combine_loss_factors(idx, a, b), idx, [0.28, 0.58])


def test_three_losses_compound():
    idx = index(0)
    a = series([0], [0.1])
    b = series([0], [0.2])
    c = series([0], [0.5])
    # 1 - 0.9*0.8*0.5 = 1 - 0.36 = 0.64
    check(combine_loss_factors(idx, a, b, c), idx, [0.64])


def test_single_loss_is_unchanged():
    idx = index(0, 1, 2)
    a = series([0, 1, 2], [0.05, 0.25, 0.75])
    # 1 - (1 - L) = L
    check(combine_loss_factors(idx, a), idx, [0.05, 0.25, 0.75])


def test_zero_loss_does_not_change_other_loss():
    idx = index(0, 1)
    a = series([0, 1], [0.15, 0.35])
    b = series([0, 1], [0.0, 0.0])
    # 1 - (1 - 0.15)*1 = 0.15; 1 - (1 - 0.35)*1 = 0.35
    check(combine_loss_factors(idx, a, b), idx, [0.15, 0.35])


def test_total_loss_of_one_dominates():
    idx = index(0)
    a = series([0], [1.0])
    b = series([0], [0.2])
    # 1 - 0.0*0.8 = 1.0
    check(combine_loss_factors(idx, a, b), idx, [1.0])


def test_order_of_losses_does_not_matter():
    idx = index(0, 1)
    a = series([0, 1], [0.1, 0.3])
    b = series([0, 1], [0.2, 0.4])
    # same as 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.6 = 0.58
    check(combine_loss_factors(idx, b, a), idx, [0.28, 0.58])


def test_default_fill_is_forward():
    idx = index(0, 1, 2, 3)
    a = series([0, 2], [0.1, 0.3])
    b = series([0], [0.2])
    # a = [.1, .1, .3, .3], b = [.2, .2, .2, .2]
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.8 = 0.44
    check(combine_loss_factors(idx, a, b), idx, [0.28, 0.28, 0.44, 0.44])


def test_backward_fill():
    idx = index(0, 1, 2, 3)
    a = series([1, 3], [0.1, 0.3])
    b = series([3], [0.2])
    # a = [.1, .1, .3, .3], b = [.2, .2, .2, .2]
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.8 = 0.44
    result = combine_loss_factors(idx, a, b, fill_method="bfill")
    check(result, idx, [0.28, 0.28, 0.44, 0.44])


def test_nearest_fill():
    idx = index(0, 1, 2, 3)
    a = series([0, 3], [0.1, 0.3])
    b = series([0, 3], [0.2, 0.4])
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.6 = 0.58
    result = combine_loss_factors(idx, a, b, fill_method="nearest")
    check(result, idx, [0.28, 0.28, 0.58, 0.58])


def test_series_with_different_indexes_are_each_filled():
    idx = index(1, 2, 3)
    a = series([0, 2], [0.1, 0.3])
    b = series([1, 3], [0.2, 0.4])
    # a = [.1, .3, .3], b = [.2, .2, .4]
    # 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.8 = 0.44; 1 - 0.7*0.6 = 0.58
    check(combine_loss_factors(idx, a, b), idx, [0.28, 0.44, 0.58])


def test_output_uses_requested_coarser_index():
    idx = index(0, 2)
    a = series([0, 1, 2, 3], [0.1, 0.9, 0.3, 0.9])
    b = series([0, 1, 2, 3], [0.2, 0.9, 0.4, 0.9])
    # values at 00:00 and 02:00: 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.6 = 0.58
    check(combine_loss_factors(idx, a, b), idx, [0.28, 0.58])


# LOOKS WRONG: the equation L_total = 1 - [1 - Π(1 - L_i)] is stated, but I expect L_total = 1 - Π(1 - L_i), because the printed form reduces to the fraction remaining rather than the total loss (two 0% losses would give a total loss of 1); the tests use the expected form.
# LOOKS WRONG: the description says the function cites the paper its equation comes from, but the documentation provided has no reference, so the equation cannot be checked against a named source.

# NOT SETTLED: requested times that the fill method cannot cover (e.g. before a series' first sample with 'ffill'), where NaN and "no loss from that series" are both sensible; which should the total be?
