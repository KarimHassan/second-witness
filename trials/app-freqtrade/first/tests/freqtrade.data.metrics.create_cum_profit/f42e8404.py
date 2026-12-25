import numpy as np
import pytest

from freqtrade.data.metrics import create_cum_profit

# pandas is not imported directly (only pytest and numpy are allowed), so the
# pandas module is obtained through pytest.
pd = pytest.importorskip("pandas")


def _candles(periods=8, freq="5min", start="2024-01-01 00:00"):
    index = pd.date_range(start, periods=periods, freq=freq, tz="UTC", name="date")
    return pd.DataFrame({"close": np.arange(periods, dtype=float) + 100.0}, index=index)


def _trades(rows):
    return pd.DataFrame(
        {
            "close_date": pd.to_datetime([date for date, _ in rows], utc=True),
            "profit_abs": [profit for _, profit in rows],
        }
    )


def _values(result, col_name="cum_profit"):
    return result[col_name].to_numpy(dtype=float)


def test_running_sum_of_profits_on_candle_timestamps():
    trades = _trades([("2024-01-01 00:05", 10.0), ("2024-01-01 00:15", -4.0),
                      ("2024-01-01 00:30", 2.5)])
    result = create_cum_profit(_candles(), trades, "cum_profit", "5m")
    expected = [
        0.0,   # 00:00: no trades, empty sum = 0
        10.0,  # 00:05: 0 + 10
        10.0,  # 00:10: unchanged
        6.0,   # 00:15: 10 - 4
        6.0,   # 00:20: unchanged
        6.0,   # 00:25: unchanged
        8.5,   # 00:30: 6 + 2.5
        8.5,   # 00:35: unchanged
    ]
    np.testing.assert_allclose(_values(result), expected)


def test_trade_closing_on_first_candle_is_counted():
    trades = _trades([("2024-01-01 00:00", 7.0), ("2024-01-01 00:10", 3.0)])
    result = create_cum_profit(_candles(periods=4), trades, "cum_profit", "5m")
    # 00:00: 7; 00:05: 7; 00:10: 7 + 3 = 10; 00:15: 10
    np.testing.assert_allclose(_values(result), [7.0, 7.0, 10.0, 10.0])


def test_trades_closing_at_same_time_are_summed():
    trades = _trades([("2024-01-01 00:10", 5.0), ("2024-01-01 00:10", 6.0),
                      ("2024-01-01 00:10", -1.0)])
    result = create_cum_profit(_candles(periods=4), trades, "cum_profit", "5m")
    # from 00:10: 5 + 6 - 1 = 10
    np.testing.assert_allclose(_values(result), [0.0, 0.0, 10.0, 10.0])


def test_unsorted_trades_accumulate_in_time_order():
    trades = _trades([("2024-01-01 00:15", 3.0), ("2024-01-01 00:05", 1.0),
                      ("2024-01-01 00:10", 2.0)])
    result = create_cum_profit(_candles(periods=5), trades, "cum_profit", "5m")
    # 0; 1; 1 + 2 = 3; 3 + 3 = 6; 6
    np.testing.assert_allclose(_values(result), [0.0, 1.0, 3.0, 6.0, 6.0])


def test_all_losses_give_negative_cumulative_profit():
    trades = _trades([("2024-01-01 00:05", -2.0), ("2024-01-01 00:10", -3.0)])
    result = create_cum_profit(_candles(periods=4), trades, "cum_profit", "5m")
    # 0; -2; -2 - 3 = -5; -5
    np.testing.assert_allclose(_values(result), [0.0, -2.0, -5.0, -5.0])


def test_mid_candle_trades_are_included_by_later_candles():
    trades = _trades([("2024-01-01 00:07", 4.0), ("2024-01-01 00:08", 1.0),
                      ("2024-01-01 00:22", 2.0)])
    result = create_cum_profit(_candles(), trades, "cum_profit", "5m")
    values = _values(result)
    # Only rows whose value does not depend on how a mid-candle close is labelled.
    # 00:00: 0
    # 00:10, 00:15: 4 + 1 = 5
    # 00:25, 00:30, 00:35: 5 + 2 = 7
    np.testing.assert_allclose(values[[0, 2, 3, 5, 6, 7]], [0.0, 5.0, 5.0, 7.0, 7.0, 7.0])


@pytest.mark.parametrize("timeframe, freq", [("1m", "1min"), ("1h", "1h"), ("1d", "1D")])
def test_other_timeframes(timeframe, freq):
    candles = _candles(periods=4, freq=freq)
    trades = _trades([(candles.index[1], 1.5), (candles.index[3], 2.0)])
    result = create_cum_profit(candles, trades, "cum_profit", timeframe)
    # 0; 1.5; 1.5; 1.5 + 2 = 3.5
    np.testing.assert_allclose(_values(result), [0.0, 1.5, 1.5, 3.5])


def test_adds_named_column_and_keeps_existing_data():
    candles = _candles(periods=3)
    original = candles.copy()
    trades = _trades([("2024-01-01 00:05", 1.0)])
    result = create_cum_profit(candles, trades, "my_profit", "5m")
    assert list(result.columns) == ["close", "my_profit"]
    assert result.index.equals(original.index)
    np.testing.assert_allclose(result["close"].to_numpy(), [100.0, 101.0, 102.0])
    # 0; 0 + 1 = 1; 1
    np.testing.assert_allclose(_values(result, "my_profit"), [0.0, 1.0, 1.0])


def test_empty_trades_raise_value_error():
    trades = _trades([("2024-01-01 00:05", 1.0)]).iloc[0:0]
    with pytest.raises(ValueError):
        create_cum_profit(_candles(), trades, "cum_profit", "5m")


# NOT SETTLED: a trade closing between two index timestamps may count on the candle containing it or the next one; are the dates candle opens, and which row should first include the trade?
# NOT SETTLED: trades may close before the first index date; should their profit be carried into the column as a starting balance or be excluded?
