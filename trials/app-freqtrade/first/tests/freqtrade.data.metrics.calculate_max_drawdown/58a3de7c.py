import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_max_drawdown

# The documentation does not list the DrawDownResult attribute names. The names used
# here come from prior knowledge of freqtrade, not from the text supplied.
#
# Definitions used:
#   equity_i            = starting_balance + cumulative profit up to trade i
#   peak_i              = highest equity reached up to trade i
#   absolute drawdown_i = peak_i - equity_i
#   relative drawdown_i = (peak_i - equity_i) / peak_i
# Every series starts with a profit, so the treatment of the initial balance
# as a peak does not affect the expected values.


def _dates(n):
    return pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")


def _trades(profits):
    return pd.DataFrame({"close_date": _dates(len(profits)), "profit_abs": profits})


# cumulative: 100, 150, 120, 60, 100, 90
# drawdown:     0,   0,  30, 90,  50, 60
PROFITS = [100.0, 50.0, -30.0, -60.0, 40.0, -10.0]


def test_max_absolute_drawdown_values_and_dates():
    result = calculate_max_drawdown(_trades(PROFITS))

    assert result.drawdown_abs == pytest.approx(90.0)  # 150 - 60
    assert result.high_value == pytest.approx(150.0)  # 100 + 50
    assert result.low_value == pytest.approx(60.0)  # 150 - 30 - 60
    assert result.high_date == _dates(6)[1]  # trade 2 sets the peak
    assert result.low_date == _dates(6)[3]  # trade 4 is the trough


def test_relative_account_drawdown_uses_starting_balance():
    result = calculate_max_drawdown(_trades(PROFITS), starting_balance=1000.0)

    assert result.drawdown_abs == pytest.approx(90.0)  # 1150 - 1060
    assert result.relative_account_drawdown == pytest.approx(90.0 / 1150.0)


def test_current_drawdown_is_measured_from_running_peak():
    result = calculate_max_drawdown(_trades(PROFITS), starting_balance=1000.0)

    assert result.current_drawdown_abs == pytest.approx(60.0)  # 1150 - 1090
    assert result.current_relative_account_drawdown == pytest.approx(60.0 / 1150.0)
    assert result.current_high_date == _dates(6)[1]


def test_current_drawdown_is_zero_after_new_high():
    # cumulative: 100, 50, 250
    result = calculate_max_drawdown(_trades([100.0, -50.0, 200.0]), starting_balance=1000.0)

    assert result.drawdown_abs == pytest.approx(50.0)  # 100 - 50
    assert result.current_drawdown_abs == pytest.approx(0.0)  # 250 - 250
    assert result.current_relative_account_drawdown == pytest.approx(0.0)  # 0 / 1250


# starting balance 100
# equity:            200, 120, 1000, 850
# absolute drawdown:   0,  80,    0, 150
# relative drawdown:   0, 0.4,    0, 0.15
TWO_DIPS = [100.0, -80.0, 880.0, -150.0]


def test_relative_false_selects_largest_absolute_drawdown():
    result = calculate_max_drawdown(_trades(TWO_DIPS), starting_balance=100.0, relative=False)

    assert result.drawdown_abs == pytest.approx(150.0)  # 1000 - 850
    assert result.relative_account_drawdown == pytest.approx(0.15)  # 150 / 1000
    assert result.high_date == _dates(4)[2]
    assert result.low_date == _dates(4)[3]


def test_relative_true_selects_largest_relative_drawdown():
    result = calculate_max_drawdown(_trades(TWO_DIPS), starting_balance=100.0, relative=True)

    assert result.drawdown_abs == pytest.approx(80.0)  # 200 - 120
    assert result.relative_account_drawdown == pytest.approx(0.4)  # 80 / 200
    assert result.high_date == _dates(4)[0]
    assert result.low_date == _dates(4)[1]


def test_trades_are_evaluated_in_date_order():
    shuffled = _trades(PROFITS).iloc[np.array([3, 0, 5, 2, 4, 1])].reset_index(drop=True)

    result = calculate_max_drawdown(shuffled)

    assert result.drawdown_abs == pytest.approx(90.0)  # same as date order: 150 - 60
    assert result.high_date == _dates(6)[1]
    assert result.low_date == _dates(6)[3]


def test_custom_date_and_value_columns():
    trades = _trades(PROFITS).rename(columns={"close_date": "when", "profit_abs": "pnl"})

    result = calculate_max_drawdown(trades, date_col="when", value_col="pnl")

    assert result.drawdown_abs == pytest.approx(90.0)  # 150 - 60
    assert result.high_date == _dates(6)[1]
    assert result.low_date == _dates(6)[3]


def test_empty_trades_raise_value_error():
    trades = pd.DataFrame(columns=["close_date", "profit_abs"])

    with pytest.raises(ValueError):
        calculate_max_drawdown(trades)


# NOT SETTLED: whether the starting balance counts as the first peak when the first trade is a loss; should that initial loss be included in the drawdown?
# NOT SETTLED: whether high_value and low_value include starting_balance; are they account balances or cumulative profit?
