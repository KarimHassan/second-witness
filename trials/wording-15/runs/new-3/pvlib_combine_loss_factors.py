import numpy as np
import pandas as pd  # required: the function only accepts pandas inputs
import pytest

from pvlib.pvsystem import combine_loss_factors

# The documented equation, 1 - [1 - prod(1 - L_i)], reduces to prod(1 - L_i),
# which is the fraction remaining rather than the total loss. The expected
# values below use the compounded total loss, 1 - prod(1 - L_i).


def hours(*values):
    return pd.DatetimeIndex([f"2021-06-01 {h:02d}:00" for h in values])


def series(times, values):
    return pd.Series(values, index=hours(*times), dtype=float)


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=0, atol=1e-12)


def test_single_loss_is_returned_unchanged():
    index = hours(0, 1)
    result = combine_loss_factors(index, series([0, 1], [0.1, 0.2]))
    # 1 - (1 - 0.1) = 0.1; 1 - (1 - 0.2) = 0.2
    check(result, index, [0.1, 0.2])


def test_two_losses_are_compounded():
    index = hours(0, 1, 2)
    a = series([0, 1, 2], [0.1, 0.2, 0.3])
    b = series([0, 1, 2], [0.05, 0.10, 0.50])
    expected = [
        0.145,  # 1 - 0.90 * 0.95
        0.28,   # 1 - 0.80 * 0.90
        0.65,   # 1 - 0.70 * 0.50
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_three_losses_are_compounded():
    index = hours(0, 1)
    a = series([0, 1], [0.1, 0.5])
    b = series([0, 1], [0.2, 0.5])
    c = series([0, 1], [0.3, 0.5])
    expected = [
        0.496,  # 1 - 0.9 * 0.8 * 0.7
        0.875,  # 1 - 0.5 * 0.5 * 0.5
    ]
    check(combine_loss_factors(index, a, b, c), index, expected)


def test_order_of_losses_does_not_matter():
    index = hours(0, 1)
    a = series([0, 1], [0.1, 0.2])
    b = series([0, 1], [0.3, 0.4])
    expected = [
        0.37,  # 1 - 0.9 * 0.7
        0.52,  # 1 - 0.8 * 0.6
    ]
    check(combine_loss_factors(index, a, b), index, expected)
    check(combine_loss_factors(index, b, a), index, expected)


def test_total_loss_of_one_component_gives_total_loss_of_one():
    index = hours(0)
    result = combine_loss_factors(index, series([0], [1.0]), series([0], [0.3]))
    # 1 - 0.0 * 0.7 = 1.0
    check(result, index, [1.0])


def test_default_fill_is_forward_for_each_series():
    index = hours(0, 1, 2, 3)
    a = series([0, 2], [0.1, 0.3])
    b = series([0, 1], [0.2, 0.4])
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.46,  # 1 - 0.9 * 0.6  (a carried from 00:00)
        0.58,  # 1 - 0.7 * 0.6  (b carried from 01:00)
        0.58,  # 1 - 0.7 * 0.6  (both carried)
    ]
    check(combine_loss_factors(index, a, b), index, expected)


def test_backward_fill_for_each_series():
    index = hours(0, 1, 2, 3)
    a = series([1, 3], [0.1, 0.3])
    b = series([2, 3], [0.2, 0.4])
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.28,  # 1 - 0.9 * 0.8
        0.44,  # 1 - 0.7 * 0.8
        0.58,  # 1 - 0.7 * 0.6
    ]
    result = combine_loss_factors(index, a, b, fill_method="bfill")
    check(result, index, expected)


def test_nearest_fill_for_each_series():
    index = hours(1, 3, 8)
    a = series([0, 10], [0.1, 0.3])
    b = series([0, 4], [0.2, 0.4])
    expected = [
        0.28,  # 1 - 0.9 * 0.8
        0.46,  # 1 - 0.9 * 0.6
        0.58,  # 1 - 0.7 * 0.6
    ]
    result = combine_loss_factors(index, a, b, fill_method="nearest")
    check(result, index, expected)


@pytest.mark.parametrize("fill_method", ["ffill", "bfill", "nearest"])
def test_constant_losses_on_matching_index(fill_method):
    index = hours(0, 1, 2)
    a = series([0, 1, 2], [0.02, 0.02, 0.02])
    b = series([0, 1, 2], [0.03, 0.03, 0.03])
    result = combine_loss_factors(index, a, b, fill_method=fill_method)
    # 1 - 0.98 * 0.97 = 0.0494
    check(result, index, [0.0494, 0.0494, 0.0494])


# LOOKS WRONG: the equation is stated as L_total = 1 - [1 - prod(1 - L_i)], expected L_total = 1 - prod(1 - L_i), because the stated form returns the remaining fraction (two 10% losses give 0.81 instead of 0.19).

# NOT SETTLED: target times that a series cannot fill (before its first sample with ffill, after its last with bfill) could give NaN or be treated as zero loss; which should the total be?

# WORDING: "resampled to match the index" suggests aggregation over intervals, but the fill methods describe reindexing; say "reindexed to the index parameter".
