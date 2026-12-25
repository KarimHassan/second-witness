import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_p_value


def _trades(values):
    return pd.DataFrame({"profit_abs": np.asarray(values, dtype=float)})


def test_no_trades_returns_one():
    # 0 trades < 2, so the documented result is 1.0
    assert calculate_p_value(_trades([]), 1000.0) == 1.0


@pytest.mark.parametrize("profit", [50.0, -50.0, 0.0])
def test_single_trade_returns_one(profit):
    # 1 trade < 2, so the documented result is 1.0
    assert calculate_p_value(_trades([profit]), 1000.0) == 1.0


@pytest.mark.parametrize(
    "profit, count",
    [(10.0, 2), (10.0, 3), (-10.0, 5), (0.0, 10), (1.0, 100)],
)
def test_zero_variance_returns_one(profit, count):
    # all returns equal profit / 1000, so variance = 0 and the result is 1.0
    assert calculate_p_value(_trades([profit] * count), 1000.0) == 1.0


@pytest.mark.parametrize(
    "values",
    [
        [10.0, 20.0],
        [-10.0, 20.0],
        [5.0, -3.0, 8.0, -1.0, 4.0],
        [-100.0, -101.0, -99.0, -100.0],
        [1000.0, -1.0, 2.0],
    ],
)
def test_result_is_within_unit_interval(values):
    result = calculate_p_value(_trades(values), 1000.0)
    # a p-value is documented to lie in [0, 1]
    assert 0.0 <= result <= 1.0


@pytest.mark.parametrize(
    "values",
    [
        [-10.0, 10.0],
        [-20.0, -10.0, 10.0, 20.0],
        [-5.0, 0.0, 5.0],
    ],
)
def test_zero_mean_gives_two_sided_p_of_one(values):
    # sum of values = 0, so mean = 0: the sample sits exactly on the null,
    # and both tails together cover the whole distribution, so p = 1
    assert calculate_p_value(_trades(values), 1000.0) == pytest.approx(1.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_consistent_profit_or_loss_is_significant(sign):
    # 50 x 10 and 50 x 11: mean = 10.5, spread = +/-0.5, n = 100
    # the mean is about 20 standard deviations of a single trade from zero,
    # so the two-sided p-value must be very small for gains and for losses
    values = sign * np.array([10.0, 11.0] * 50)
    assert calculate_p_value(_trades(values), 1000.0) < 0.001


def test_noisy_near_zero_mean_is_not_significant():
    # 50 x 100 and 50 x -99: mean = 0.5, sd about 99.5
    # standard error about 99.5 / sqrt(100) = 9.95, mean / SE about 0.05
    values = [100.0, -99.0] * 50
    assert calculate_p_value(_trades(values), 10000.0) > 0.5


def test_negating_profits_keeps_two_sided_p_value():
    values = np.array([12.0, -4.0, 7.0, 3.0, -2.0, 9.0])
    # H0 is mean = 0 and the test is two-sided, so p(x) = p(-x)
    positive = calculate_p_value(_trades(values), 1000.0)
    negative = calculate_p_value(_trades(-values), 1000.0)
    assert positive == pytest.approx(negative)


def test_scaling_profits_and_balance_together_keeps_p_value():
    values = np.array([12.0, -4.0, 7.0, 3.0, -2.0, 9.0])
    # (10 * profit_abs) / (10 * 1000) = profit_abs / 1000, the same returns
    base = calculate_p_value(_trades(values), 1000.0)
    scaled = calculate_p_value(_trades(10 * values), 10000.0)
    assert scaled == pytest.approx(base)


def test_trade_order_does_not_matter():
    values = [12.0, -4.0, 7.0, 3.0, -2.0, 9.0]
    # the sample mean and its distribution under H0 do not depend on order
    forward = calculate_p_value(_trades(values), 1000.0)
    backward = calculate_p_value(_trades(values[::-1]), 1000.0)
    assert forward == pytest.approx(backward)


# NOT SETTLED: the statistical test is not named (e.g. one-sample t-test, normal approximation or resampling), so exact p-values are untested; which test and which variance estimator should be used?
