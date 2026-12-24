# pandas is imported because the function only accepts a DatetimeIndex and Series.
import numpy as np
import pandas as pd
import pytest

from pvlib.pvsystem import combine_loss_factors

# Expected values use L_total = 1 - prod(1 - L_i), the standard compounding of
# loss fractions. The equation as printed has an extra bracket (see end of file).


def hours(*h):
    return pd.DatetimeIndex(
        [pd.Timestamp("2021-06-01") + pd.Timedelta(hours=x) for x in h]
    )


def check(result, index, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(
        result.to_numpy(dtype=float), expected, rtol=0, atol=1e-12
    )


def test_two_losses_are_compounded():
    index = hours(0, 1)
    a = pd.Series([0.10, 0.20], index=index)
    b = pd.Series([0.05, 0.50], index=index)
    result = combine_loss_factors(index, a, b)
    # 1 - 0.90*0.95 = 1 - 0.855 = 0.145
    # 1 - 0.80*0.50 = 1 - 0.400 = 0.600
    check(result, index, [0.145, 0.600])


def test_three_losses_are_compounded():
    index = hours(0)
    losses = [pd.Series([x], index=index) for x in (0.1, 0.2, 0.3)]
    result = combine_loss_factors(index, *losses)
    # 1 - 0.9*0.8*0.7 = 1 - 0.504 = 0.496
    check(result, index, [0.496])


def test_single_loss_is_unchanged():
    index = hours(0, 1, 2)
    a = pd.Series([0.02, 0.15, 0.40], index=index)
    result = combine_loss_factors(index, a)
    # 1 - (1 - L) = L
    check(result, index, [0.02, 0.15, 0.40])


def test_zero_loss_does_not_change_total():
    index = hours(0, 1)
    a = pd.Series([0.25, 0.35], index=index)
    zero = pd.Series([0.0, 0.0], index=index)
    result = combine_loss_factors(index, a, zero)
    # 1 - 0.75*1 = 0.25; 1 - 0.65*1 = 0.35
    check(result, index, [0.25, 0.35])


def test_total_loss_in_one_factor_gives_total_loss():
    index = hours(0)
    a = pd.Series([1.0], index=index)
    b = pd.Series([0.3], index=index)
    result = combine_loss_factors(index, a, b)
    # 1 - 0.0*0.7 = 1.0
    check(result, index, [1.0])


def test_order_of_losses_does_not_matter():
    index = hours(0)
    a = pd.Series([0.12], index=index)
    b = pd.Series([0.34], index=index)
    # 1 - 0.88*0.66 = 1 - 0.5808 = 0.4192
    check(combine_loss_factors(index, a, b), index, [0.4192])
    check(combine_loss_factors(index, b, a), index, [0.4192])


def test_default_fill_is_forward():
    index = hours(0, 2, 7, 10)
    a = pd.Series([0.1, 0.3], index=hours(0, 10))
    b = pd.Series([0.2, 0.2, 0.2, 0.2], index=index)
    result = combine_loss_factors(index, a, b)
    # a filled: 0.1, 0.1, 0.1, 0.3
    # 1 - 0.9*0.8 = 0.28 (three times); 1 - 0.7*0.8 = 0.44
    check(result, index, [0.28, 0.28, 0.28, 0.44])


@pytest.mark.parametrize(
    "method, expected",
    [
        # a filled 0.1, 0.1, 0.1, 0.3; 1 - 0.9*0.8 = 0.28; 1 - 0.7*0.8 = 0.44
        ("ffill", [0.28, 0.28, 0.28, 0.44]),
        # a filled 0.1, 0.3, 0.3, 0.3
        ("bfill", [0.28, 0.44, 0.44, 0.44]),
        # 02:00 is nearer 00:00 and 07:00 is nearer 10:00: 0.1, 0.1, 0.3, 0.3
        ("nearest", [0.28, 0.28, 0.44, 0.44]),
    ],
)
def test_fill_methods(method, expected):
    index = hours(0, 2, 7, 10)
    a = pd.Series([0.1, 0.3], index=hours(0, 10))
    b = pd.Series([0.2, 0.2, 0.2, 0.2], index=index)
    result = combine_loss_factors(index, a, b, fill_method=method)
    check(result, index, expected)


def test_series_with_different_indexes_are_aligned_to_target():
    index = hours(1, 3, 5)
    a = pd.Series([0.1, 0.2, 0.3], index=hours(0, 2, 4))
    b = pd.Series([0.5, 0.4], index=hours(0, 5))
    result = combine_loss_factors(index, a, b)
    # a filled: 0.1, 0.2, 0.3; b filled: 0.5, 0.5, 0.4
    # 1 - 0.9*0.5 = 0.55
    # 1 - 0.8*0.5 = 0.60
    # 1 - 0.7*0.6 = 0.58
    check(result, index, [0.55, 0.60, 0.58])


def test_result_uses_target_index_when_inputs_are_denser():
    index = hours(0, 2)
    a = pd.Series([0.1, 0.9, 0.2], index=hours(0, 1, 2))
    b = pd.Series([0.1, 0.9, 0.1], index=hours(0, 1, 2))
    result = combine_loss_factors(index, a, b)
    # 00:00: 1 - 0.9*0.9 = 0.19
    # 02:00: 1 - 0.8*0.9 = 0.28
    check(result, index, [0.19, 0.28])


# LOOKS WRONG: the equation is L_total = 1 - [1 - prod(1 - L_i)], I would expect L_total = 1 - prod(1 - L_i), because the printed form reduces to the fraction remaining rather than the total loss (the tests use the expected form).
# LOOKS WRONG: the task says the documentation cites the source paper, I would expect a reference in the docstring, but none is there, so the equation cannot be checked against a source.

# NOT SETTLED: a target time with no fill value (for example, before a series' first sample under ffill), should the total there be NaN or should that series count as zero loss?
