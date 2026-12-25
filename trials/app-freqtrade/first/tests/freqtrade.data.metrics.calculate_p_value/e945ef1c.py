import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_p_value

# Reference definition: the one-sample Student t-test of H0: mean = 0, the standard
# test for a mean when the variance is estimated from the sample.
#   r_i = profit_abs_i / starting_balance
#   t   = mean(r) / (std(r, ddof=1) / sqrt(n)),  df = n - 1
# Closed forms of the two-sided p-value for small df:
#   df=1: p = 1 - (2/pi) * atan(|t|)
#   df=2: p = 1 - |t| / sqrt(2 + t^2)
#   df=3: p = 1 - (2/pi) * (atan(x) + x / (1 + x^2)),  x = |t| / sqrt(3)
#   df=4: p = 1 - 1.5 * s * (1 - s^2 / 3),             s = |t| / sqrt(t^2 + 4)


def _trades(profits):
    return pd.DataFrame({"profit_abs": np.asarray(profits, dtype=float)})


def test_two_trades_matches_t_distribution_df1():
    # r = [0.01, 0.03], mean = 0.02, std = sqrt(0.0002), se = 0.01, t = 2
    # p = 1 - (2/pi) * atan(2) = 0.2951672...
    expected = 1 - (2 / np.pi) * np.arctan(2)
    assert calculate_p_value(_trades([10, 30]), 1000) == pytest.approx(expected, rel=1e-9)


def test_three_trades_matches_t_distribution_df2():
    # profits [10, 20, 30]: mean = 20, std = 10, t = 20 / (10 / sqrt(3)) = sqrt(12)
    # p = 1 - sqrt(12) / sqrt(2 + 12) = 1 - sqrt(6/7) = 0.0741799...
    expected = 1 - np.sqrt(6 / 7)
    assert calculate_p_value(_trades([10, 20, 30]), 1000) == pytest.approx(expected, rel=1e-9)


def test_four_trades_matches_t_distribution_df3():
    # profits [1, 2, 3, 4]: mean = 2.5, var = 5/3, se = sqrt(5/12), t = sqrt(15)
    # x = sqrt(15) / sqrt(3) = sqrt(5)
    # p = 1 - (2/pi) * (atan(sqrt(5)) + sqrt(5) / 6)
    expected = 1 - (2 / np.pi) * (np.arctan(np.sqrt(5)) + np.sqrt(5) / 6)
    assert calculate_p_value(_trades([1, 2, 3, 4]), 100) == pytest.approx(expected, rel=1e-9)


def test_five_trades_with_mixed_signs_matches_t_distribution_df4():
    # profits [-1, 0, 1, 2, 3]: mean = 1, var = 2.5, se = sqrt(0.5), t = sqrt(2)
    # s = sqrt(2) / sqrt(6) = 1 / sqrt(3)
    # p = 1 - 1.5 / sqrt(3) * (1 - 1/9) = 1 - 4 * sqrt(3) / 9 = 0.2301996...
    expected = 1 - 4 * np.sqrt(3) / 9
    assert calculate_p_value(_trades([-1, 0, 1, 2, 3]), 100) == pytest.approx(expected, rel=1e-9)


def test_negative_mean_gives_same_two_sided_p_value():
    # profits [-10, -20, -30]: t = -sqrt(12), two-sided p = 1 - sqrt(6/7)
    expected = 1 - np.sqrt(6 / 7)
    assert calculate_p_value(_trades([-10, -20, -30]), 1000) == pytest.approx(expected, rel=1e-9)


def test_zero_mean_gives_p_value_one():
    # profits [-10, 0, 10]: mean = 0, t = 0, p = 1
    assert calculate_p_value(_trades([-10, 0, 10]), 1000) == pytest.approx(1.0)


@pytest.mark.parametrize("balance", [1, 100, 1000, 250000])
def test_result_does_not_depend_on_starting_balance(balance):
    # Dividing by the balance scales mean and std equally, so t = sqrt(12)
    expected = 1 - np.sqrt(6 / 7)
    assert calculate_p_value(_trades([10, 20, 30]), balance) == pytest.approx(expected, rel=1e-9)


def test_trade_order_does_not_matter():
    # Same sample as [10, 20, 30]: p = 1 - sqrt(6/7)
    expected = 1 - np.sqrt(6 / 7)
    assert calculate_p_value(_trades([30, 10, 20]), 1000) == pytest.approx(expected, rel=1e-9)


def test_other_columns_are_ignored():
    # Only profit_abs counts: [10, 30] gives t = 2, df = 1
    trades = pd.DataFrame({"profit_abs": [10.0, 30.0], "profit_ratio": [-0.5, 0.9]})
    expected = 1 - (2 / np.pi) * np.arctan(2)
    assert calculate_p_value(trades, 1000) == pytest.approx(expected, rel=1e-9)


def test_strong_evidence_gives_small_p_value_within_range():
    # 100 values alternating 9 and 11: mean = 10, std is about 1.005, t is about 99.5
    result = calculate_p_value(_trades([9, 11] * 50), 1000)
    assert 0.0 <= result < 1e-20


@pytest.mark.parametrize("profits", [[], [50.0], [-50.0]])
def test_fewer_than_two_trades_returns_one(profits):
    # Documented: fewer than two trades returns 1.0
    assert calculate_p_value(_trades(profits), 1000) == 1.0


@pytest.mark.parametrize(
    "profits",
    [[0.0, 0.0, 0.0], [5.0, 5.0], [5.0, 5.0, 5.0], [1.0] * 10, [-7.0] * 7],
)
def test_zero_variance_returns_one(profits):
    # Documented: identical returns have zero variance and give 1.0
    assert calculate_p_value(_trades(profits), 1000) == 1.0


# LOOKS WRONG: zero-variance samples are documented to return 1.0 ("no evidence"), but for identical nonzero profits I would expect an undefined result or a limit of p -> 0, since |t| grows without bound as the variance shrinks around a nonzero mean.
