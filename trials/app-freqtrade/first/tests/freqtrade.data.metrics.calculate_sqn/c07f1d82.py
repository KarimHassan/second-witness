import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sqn

# SQN (Van K. Tharp) = sqrt(N) * mean(profit) / std(profit)
# The documentation does not say whether std is the sample (ddof=1) or
# population (ddof=0) form, so exact-value tests accept either one, and a
# separate test requires the same form to be used for different inputs.
# All inputs have N <= 100, so a cap on N at 100 does not affect them.
TOL = 1e-4


def _sqn(profits, balance=1000.0):
    return calculate_sqn(pd.DataFrame({"profit_abs": profits}), balance)


def _assert_one_of(result, sample, population):
    assert (
        result == pytest.approx(sample, abs=TOL)
        or result == pytest.approx(population, abs=TOL)
    ), f"got {result}, expected {sample} (ddof=1) or {population} (ddof=0)"


def test_all_winning_trades():
    # N=3, mean=20, squared deviations=100+0+100=200
    # ddof=1: std=sqrt(200/2)=10      -> sqrt(3)*20/10      = 3.464102
    # ddof=0: std=sqrt(200/3)=8.16497 -> sqrt(3)*20/8.16497 = 4.242641
    _assert_one_of(_sqn([10.0, 20.0, 30.0]), 3.464102, 4.242641)


def test_all_losing_trades():
    # Mirror of [10, 20, 30]: mean=-20, same std, so the sign flips
    _assert_one_of(_sqn([-10.0, -20.0, -30.0]), -3.464102, -4.242641)


def test_mixed_two_trades():
    # N=2, mean=25, squared deviations=75^2+75^2=11250
    # ddof=1: std=sqrt(11250)=106.066 -> sqrt(2)*25/106.066 = 0.333333
    # ddof=0: std=sqrt(5625)=75       -> sqrt(2)*25/75      = 0.471405
    _assert_one_of(_sqn([100.0, -50.0]), 0.333333, 0.471405)


def test_mixed_five_trades():
    # N=5, sum=15, mean=3, squared deviations=4+36+25+25+16=106
    # ddof=1: sqrt(5)*3/sqrt(106/4) = 1.303109
    # ddof=0: sqrt(5)*3/sqrt(106/5) = 1.456920
    _assert_one_of(_sqn([5.0, -3.0, 8.0, -2.0, 7.0]), 1.303109, 1.456920)


def test_same_std_convention_across_inputs():
    # ddof=1 gives 3.464102 and 0.333333; ddof=0 gives 4.242641 and 0.471405
    first = _sqn([10.0, 20.0, 30.0])
    second = _sqn([100.0, -50.0])
    sample = np.allclose([first, second], [3.464102, 0.333333], rtol=0, atol=TOL)
    population = np.allclose([first, second], [4.242641, 0.471405], rtol=0, atol=TOL)
    assert sample or population


def test_zero_mean_gives_zero():
    # mean=(10-10+5-5)/4=0 -> SQN = sqrt(4)*0/std = 0
    assert _sqn([10.0, -10.0, 5.0, -5.0]) == pytest.approx(0.0, abs=TOL)


def test_trade_order_does_not_matter():
    # mean, std and N do not depend on order
    assert _sqn([5.0, -3.0, 8.0, -2.0, 7.0]) == pytest.approx(
        _sqn([8.0, 7.0, 5.0, -2.0, -3.0]), abs=TOL
    )


def test_scaling_profits_does_not_change_sqn():
    # (k*mean)/(k*std) = mean/std for k > 0
    base = [5.0, -3.0, 8.0, -2.0, 7.0]
    scaled = [p * 37.0 for p in base]
    assert _sqn(scaled) == pytest.approx(_sqn(base), abs=TOL)


def test_starting_balance_does_not_change_sqn():
    # (mean/B)/(std/B) = mean/std
    profits = [5.0, -3.0, 8.0, -2.0, 7.0]
    assert _sqn(profits, 100.0) == pytest.approx(_sqn(profits, 50000.0), abs=TOL)


def test_more_trades_increase_magnitude():
    # Repeating [10, 30] k times: N=2k, mean=20, squared deviations=200k
    # k=2:  ddof=1: sqrt(4)*20/sqrt(400/3)    = 3.464102
    #       ddof=0: sqrt(4)*20/10             = 4.0
    # k=8:  ddof=1: sqrt(16)*20/sqrt(1600/15) = 7.745967
    #       ddof=0: sqrt(16)*20/10            = 8.0
    _assert_one_of(_sqn([10.0, 30.0] * 2), 3.464102, 4.0)
    _assert_one_of(_sqn([10.0, 30.0] * 8), 7.745967, 8.0)


def test_extra_columns_are_ignored():
    # Only profit_abs is documented as required: same values as [10, 20, 30]
    trades = pd.DataFrame(
        {"pair": ["A/B", "C/D", "E/F"], "profit_abs": [10.0, 20.0, 30.0]}
    )
    _assert_one_of(calculate_sqn(trades, 1000.0), 3.464102, 4.242641)


# LOOKS WRONG: "takes into account both the number of trades and their standard deviation" omits the mean; I would expect expectancy to be named, since Tharp's SQN is sqrt(N) * mean / std.
# LOOKS WRONG: the input is profit_abs with starting_balance, but Tharp defines SQN on R-multiples (profit per unit of initial risk); the two differ when risk varies between trades.

# NOT SETTLED: standard deviation form. Should it be the sample (ddof=1) or population (ddof=0) standard deviation?
# NOT SETTLED: more than 100 trades. Should N be capped at 100, as in Tharp's commonly cited convention, or be the full trade count?
