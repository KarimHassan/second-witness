import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_max_drawdown


def day(n):
    return pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=n - 1)


def make_trades(profits, date_col="close_date", value_col="profit_abs"):
    return pd.DataFrame(
        {
            date_col: [day(i + 1) for i in range(len(profits))],
            value_col: np.array(profits, dtype=float),
        }
    )


# Cumulative profit: 100, 150, 120, 60, 100, 90
PROFITS = [100, 50, -30, -60, 40, -10]


def test_absolute_max_drawdown_amount_dates_and_values():
    result = calculate_max_drawdown(make_trades(PROFITS))
    assert abs(result.drawdown_abs) == pytest.approx(90)  # 150 - 60
    assert result.high_date == day(2)  # peak of 150
    assert result.low_date == day(4)  # trough of 60
    assert result.high_value == pytest.approx(150)  # 100 + 50
    assert result.low_value == pytest.approx(60)  # 150 - 30 - 60


def test_current_drawdown():
    result = calculate_max_drawdown(make_trades(PROFITS))
    assert result.current_high_date == day(2)  # running peak is still 150
    assert result.current_high_value == pytest.approx(150)  # 100 + 50
    assert abs(result.current_drawdown_abs) == pytest.approx(60)  # 150 - 90


def test_relative_drawdown_uses_starting_balance():
    result = calculate_max_drawdown(make_trades(PROFITS), starting_balance=1000)
    assert abs(result.drawdown_abs) == pytest.approx(90)  # 1150 - 1060
    assert result.relative_account_drawdown == pytest.approx(90 / 1150)  # peak balance 1000 + 150
    assert result.current_relative_account_drawdown == pytest.approx(60 / 1150)  # (1150 - 1090) / 1150


# Starting balance 100, balances: 200, 100, 900, 700
# First fall: 100 absolute, 100/200 = 0.5 relative
# Second fall: 200 absolute, 200/900 = 0.222 relative
MIXED = [100, -100, 800, -200]


def test_relative_false_selects_largest_absolute_drawdown():
    result = calculate_max_drawdown(make_trades(MIXED), starting_balance=100, relative=False)
    assert abs(result.drawdown_abs) == pytest.approx(200)  # 900 - 700
    assert result.high_date == day(3)
    assert result.low_date == day(4)
    assert result.relative_account_drawdown == pytest.approx(200 / 900)  # fall / peak balance


def test_relative_true_selects_largest_relative_drawdown():
    result = calculate_max_drawdown(make_trades(MIXED), starting_balance=100, relative=True)
    assert abs(result.drawdown_abs) == pytest.approx(100)  # 200 - 100
    assert result.high_date == day(1)
    assert result.low_date == day(2)
    assert result.relative_account_drawdown == pytest.approx(0.5)  # 100 / 200


def test_custom_column_names():
    trades = make_trades(PROFITS, date_col="when", value_col="pnl")
    result = calculate_max_drawdown(trades, date_col="when", value_col="pnl")
    assert abs(result.drawdown_abs) == pytest.approx(90)  # 150 - 60
    assert result.high_date == day(2)
    assert result.low_date == day(4)


def test_row_order_does_not_change_chronological_result():
    trades = make_trades(PROFITS).iloc[[3, 0, 5, 2, 1, 4]].reset_index(drop=True)
    result = calculate_max_drawdown(trades)
    assert abs(result.drawdown_abs) == pytest.approx(90)  # date order: 150 - 60
    assert result.high_date == day(2)
    assert result.low_date == day(4)


def test_empty_trades_raises_value_error():
    with pytest.raises(ValueError):
        calculate_max_drawdown(make_trades([]))


# LOOKS WRONG: the trades parameter "requires columns close_date and profit_abs", I would expect the columns named by date_col and value_col to be required, since both are configurable.

# NOT SETTLED: when the first trades lose money, is the initial high the starting balance (zero profit) or the cumulative value after the first trade, and what high_date should it have?
# NOT SETTLED: do high_value, low_value and current_high_value include starting_balance, and are the drawdown amounts returned as positive or negative numbers?
