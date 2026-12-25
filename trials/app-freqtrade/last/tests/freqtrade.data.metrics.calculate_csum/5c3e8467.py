import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_csum


def make_trades(profit_abs):
    n = len(profit_abs)
    return pd.DataFrame(
        {
            "close_date": pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC"),
            # Deliberately unrelated to profit_abs, so that using the wrong column is detected
            "profit_percent": np.linspace(0.001, 0.002, n),
            "profit_abs": np.array(profit_abs, dtype=float),
        }
    )


def test_returns_tuple_of_two_values():
    result = calculate_csum(make_trades([-2, 5, -7, 10]))
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_min_and_max_of_cumulative_profit():
    low, high = calculate_csum(make_trades([-2, 5, -7, 10]))
    # cumsum: -2, -2+5=3, 3-7=-4, -4+10=6
    assert low == pytest.approx(-4)  # min(-2, 3, -4, 6) = -4
    assert high == pytest.approx(6)  # max(-2, 3, -4, 6) = 6


def test_default_starting_balance_is_zero():
    trades = make_trades([-2, 5, -7, 10])
    # adding a balance of 0 leaves (-4, 6) unchanged
    assert calculate_csum(trades) == pytest.approx(calculate_csum(trades, 0))


def test_starting_balance_is_added_to_both_results():
    low, high = calculate_csum(make_trades([-2, 5, -7, 10]), starting_balance=100)
    assert low == pytest.approx(96)  # 100 + (-4) = 96
    assert high == pytest.approx(106)  # 100 + 6 = 106


def test_fractional_profits_and_balance():
    low, high = calculate_csum(make_trades([0.5, -1.25, 2.0, -0.25]), starting_balance=10.5)
    # cumsum: 0.5, -0.75, 1.25, 1.0
    assert low == pytest.approx(9.75)  # 10.5 + (-0.75) = 9.75
    assert high == pytest.approx(11.75)  # 10.5 + 1.25 = 11.75


def test_extremes_are_of_running_total_not_single_trades():
    low, high = calculate_csum(make_trades([-3, -4, 6, 5, 4]))
    # cumsum: -3, -7, -1, 4, 8
    assert low == pytest.approx(-7)  # single-trade minimum would be -4
    assert high == pytest.approx(8)  # single-trade maximum would be 6


def test_empty_trades_raises_value_error():
    trades = pd.DataFrame(columns=["close_date", "profit_percent", "profit_abs"])
    with pytest.raises(ValueError):
        calculate_csum(trades)


# LOOKS WRONG: the required columns are listed as close_date and profit_percent, but I would expect profit_abs instead of profit_percent, since the return value is stated to be the cumsum of profit_abs.

# NOT SETTLED: whether the running total follows row order or close_date order; should unsorted trades be sorted by close_date before summing?
# NOT SETTLED: whether the starting balance before the first trade counts as a high or low point; for all-winning or all-losing trades, should it be returned as the minimum or maximum?
