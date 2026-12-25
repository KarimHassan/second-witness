import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import create_cum_profit


def _make_df(periods=6, freq="5min"):
    index = pd.date_range("2024-01-01 00:00", periods=periods, freq=freq, tz="UTC")
    return pd.DataFrame({"close": np.arange(periods, dtype=float) + 100.0}, index=index)


def _make_trades(rows):
    return pd.DataFrame(
        {
            "close_date": pd.to_datetime([r[0] for r in rows], utc=True),
            "profit_abs": [float(r[1]) for r in rows],
        }
    )


def test_adds_exactly_one_column_and_keeps_data():
    df = _make_df()
    original = df.copy()
    trades = _make_trades([("2024-01-01 00:10", 2.0)])

    result = create_cum_profit(df, trades, "cum_profit", "5m")

    # one original column "close" + one new column "cum_profit"
    assert list(result.columns) == ["close", "cum_profit"]
    pd.testing.assert_index_equal(result.index, original.index)
    pd.testing.assert_series_equal(result["close"], original["close"])


def test_uses_requested_column_name():
    trades = _make_trades([("2024-01-01 00:10", 2.0)])

    result = create_cum_profit(_make_df(), trades, "my_strategy", "5m")

    assert "my_strategy" in result.columns


def test_cumulative_sum_of_profits_and_losses():
    trades = _make_trades(
        [
            ("2024-01-01 00:05", 10.0),
            ("2024-01-01 00:15", -4.0),
            ("2024-01-01 00:20", 1.5),
        ]
    )

    result = create_cum_profit(_make_df(), trades, "cum", "5m")

    # 00:00: 0
    # 00:05: 0 + 10 = 10
    # 00:10: 10 (no trade)
    # 00:15: 10 - 4 = 6
    # 00:20: 6 + 1.5 = 7.5
    # 00:25: 7.5 (no trade)
    expected = [0.0, 10.0, 10.0, 6.0, 7.5, 7.5]
    np.testing.assert_allclose(result["cum"].to_numpy(dtype=float), expected)


def test_trade_closing_on_first_date_is_counted():
    trades = _make_trades([("2024-01-01 00:00", 3.0), ("2024-01-01 00:10", 2.0)])

    result = create_cum_profit(_make_df(periods=4), trades, "cum", "5m")

    # 00:00: 3; 00:05: 3; 00:10: 3 + 2 = 5; 00:15: 5
    expected = [3.0, 3.0, 5.0, 5.0]
    np.testing.assert_allclose(result["cum"].to_numpy(dtype=float), expected)


def test_multiple_trades_at_same_time_are_summed():
    trades = _make_trades(
        [
            ("2024-01-01 00:10", 5.0),
            ("2024-01-01 00:10", 7.0),
            ("2024-01-01 00:10", -2.0),
        ]
    )

    result = create_cum_profit(_make_df(periods=4), trades, "cum", "5m")

    # 00:10: 5 + 7 - 2 = 10
    expected = [0.0, 0.0, 10.0, 10.0]
    np.testing.assert_allclose(result["cum"].to_numpy(dtype=float), expected)


def test_unsorted_trades_accumulate_by_close_date():
    trades = _make_trades(
        [
            ("2024-01-01 00:15", 4.0),
            ("2024-01-01 00:05", 1.0),
            ("2024-01-01 00:10", 2.0),
        ]
    )

    result = create_cum_profit(_make_df(periods=5), trades, "cum", "5m")

    # 00:05: 1; 00:10: 1 + 2 = 3; 00:15: 3 + 4 = 7; 00:20: 7
    expected = [0.0, 1.0, 3.0, 7.0, 7.0]
    np.testing.assert_allclose(result["cum"].to_numpy(dtype=float), expected)


def test_trades_inside_candles_are_included_in_later_rows():
    trades = _make_trades([("2024-01-01 00:06", 8.0), ("2024-01-01 00:17", -3.0)])

    result = create_cum_profit(_make_df(), trades, "cum", "5m")

    # before any close (00:00): 0
    assert result["cum"].iloc[0] == pytest.approx(0.0)
    # 00:10, after the first close and before the second: 8
    assert result["cum"].iloc[2] == pytest.approx(8.0)
    # 00:20 and 00:25, after both: 8 - 3 = 5
    assert result["cum"].iloc[4] == pytest.approx(5.0)
    assert result["cum"].iloc[5] == pytest.approx(5.0)


def test_hourly_timeframe():
    trades = _make_trades([("2024-01-01 01:00", 100.0), ("2024-01-01 03:00", 50.0)])

    result = create_cum_profit(_make_df(periods=5, freq="1h"), trades, "cum", "1h")

    # 01:00: 100; 02:00: 100; 03:00: 100 + 50 = 150; 04:00: 150
    expected = [0.0, 100.0, 100.0, 150.0, 150.0]
    np.testing.assert_allclose(result["cum"].to_numpy(dtype=float), expected)


def test_empty_trades_raises_value_error():
    trades = pd.DataFrame(
        {
            "close_date": pd.Series([], dtype="datetime64[ns, UTC]"),
            "profit_abs": pd.Series([], dtype=float),
        }
    )

    with pytest.raises(ValueError):
        create_cum_profit(_make_df(), trades, "cum", "5m")


# NOT SETTLED: A trade closing partway through a candle may be booked to that candle's row or the next one. Which row should first include it?
# NOT SETTLED: Trades closing before the first date of df may be carried into the starting total or ignored. Should they count?
