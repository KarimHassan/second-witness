import numpy as np
import pandas as pd
import pytest

from freqtrade.data.converter.trade_converter import trades_to_ohlcv

COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def make_trades(rows):
    """Build a trades DataFrame from (UTC time, price, amount) tuples."""
    dates = pd.to_datetime([r[0] for r in rows], utc=True)
    prices = [float(r[1]) for r in rows]
    amounts = [float(r[2]) for r in rows]
    return pd.DataFrame(
        {
            "timestamp": [int(d.timestamp() * 1000) for d in dates],
            "date": dates,
            "id": [str(i) for i in range(len(rows))],
            "type": ["limit"] * len(rows),
            "side": ["buy" if i % 2 == 0 else "sell" for i in range(len(rows))],
            "price": prices,
            "amount": amounts,
            "cost": [p * a for p, a in zip(prices, amounts)],
        }
    )


def assert_candles(result, expected):
    """expected: list of (date, open, high, low, close, volume)."""
    assert len(result) == len(expected)
    for i, (date, *values) in enumerate(expected):
        row = result.iloc[i]
        assert row["date"] == pd.Timestamp(date, tz="UTC")
        actual = [row[c] for c in COLUMNS[1:]]
        np.testing.assert_allclose(np.array(actual, dtype=float), values)


def test_result_is_dataframe_with_ohlcv_columns():
    trades = make_trades([("2024-01-01 00:00:10", 100, 1)])
    result = trades_to_ohlcv(trades, "1m")
    assert isinstance(result, pd.DataFrame)
    assert set(COLUMNS).issubset(result.columns)


def test_single_trade_gives_flat_candle():
    trades = make_trades([("2024-01-01 00:00:10", 100, 2.5)])
    result = trades_to_ohlcv(trades, "1m")
    assert_candles(
        result,
        # open = high = low = close = only price 100; volume = 2.5
        [("2024-01-01 00:00:00", 100, 100, 100, 100, 2.5)],
    )


def test_one_minute_candle_aggregation():
    trades = make_trades(
        [
            ("2024-01-01 00:00:05", 100, 1.0),
            ("2024-01-01 00:00:15", 110, 2.0),
            ("2024-01-01 00:00:30", 90, 0.5),
            ("2024-01-01 00:00:55", 105, 1.5),
        ]
    )
    result = trades_to_ohlcv(trades, "1m")
    assert_candles(
        result,
        # open = first 100; high = max 110; low = min 90; close = last 105
        # volume = 1.0 + 2.0 + 0.5 + 1.5 = 5.0
        [("2024-01-01 00:00:00", 100, 110, 90, 105, 5.0)],
    )


def test_consecutive_candles_are_aggregated_separately():
    trades = make_trades(
        [
            ("2024-01-01 00:00:10", 10, 1),
            ("2024-01-01 00:00:50", 12, 2),
            ("2024-01-01 00:01:10", 20, 3),
            ("2024-01-01 00:01:50", 18, 4),
            ("2024-01-01 00:02:30", 15, 5),
        ]
    )
    result = trades_to_ohlcv(trades, "1m")
    assert_candles(
        result,
        [
            # O=10, H=max(10,12)=12, L=10, C=12, V=1+2=3
            ("2024-01-01 00:00:00", 10, 12, 10, 12, 3),
            # O=20, H=20, L=18, C=18, V=3+4=7
            ("2024-01-01 00:01:00", 20, 20, 18, 18, 7),
            # single trade: O=H=L=C=15, V=5
            ("2024-01-01 00:02:00", 15, 15, 15, 15, 5),
        ],
    )


def test_five_minute_candles_align_to_clock():
    trades = make_trades(
        [
            ("2024-01-01 00:03:00", 50, 1),
            ("2024-01-01 00:04:00", 55, 1),
            ("2024-01-01 00:06:00", 52, 2),
            ("2024-01-01 00:09:00", 48, 3),
        ]
    )
    result = trades_to_ohlcv(trades, "5m")
    assert_candles(
        result,
        [
            # 00:00-00:05: O=50, H=55, L=50, C=55, V=1+1=2
            ("2024-01-01 00:00:00", 50, 55, 50, 55, 2),
            # 00:05-00:10: O=52, H=52, L=48, C=48, V=2+3=5
            ("2024-01-01 00:05:00", 52, 52, 48, 48, 5),
        ],
    )


def test_one_hour_candle():
    trades = make_trades(
        [
            ("2024-01-01 13:05:00", 200, 0.1),
            ("2024-01-01 13:25:00", 180, 0.2),
            ("2024-01-01 13:45:00", 230, 0.3),
            ("2024-01-01 13:59:00", 210, 0.4),
        ]
    )
    result = trades_to_ohlcv(trades, "1h")
    assert_candles(
        result,
        # O=200, H=230, L=180, C=210, V=0.1+0.2+0.3+0.4=1.0
        [("2024-01-01 13:00:00", 200, 230, 180, 210, 1.0)],
    )


def test_daily_candles():
    trades = make_trades(
        [
            ("2024-01-01 01:00:00", 5, 10),
            ("2024-01-01 23:00:00", 7, 20),
            ("2024-01-02 12:00:00", 6, 30),
        ]
    )
    result = trades_to_ohlcv(trades, "1d")
    assert_candles(
        result,
        [
            # O=5, H=7, L=5, C=7, V=10+20=30
            ("2024-01-01 00:00:00", 5, 7, 5, 7, 30),
            # single trade: price 6, V=30
            ("2024-01-02 00:00:00", 6, 6, 6, 6, 30),
        ],
    )


def test_total_volume_is_preserved():
    trades = make_trades(
        [(f"2024-01-01 00:{m:02d}:30", 100 + m, m + 1) for m in range(10)]
    )
    result = trades_to_ohlcv(trades, "5m")
    # 1 + 2 + ... + 10 = 55
    assert result["volume"].sum() == pytest.approx(55)


def test_empty_trades_raise_value_error():
    trades = make_trades([("2024-01-01 00:00:10", 100, 1)]).iloc[0:0]
    with pytest.raises(ValueError):
        trades_to_ohlcv(trades, "1m")


# LOOKS WRONG: `trades` is described as a "List of trades, as returned by ccxt.fetch_trades", I would expect a DataFrame with named columns, because the signature says DataFrame while ccxt returns a list of dicts.

# NOT SETTLED: the docs do not say which column holds the trade time (ccxt gives `timestamp` and `datetime`; these tests also supply `date`): which columns does the DataFrame need?
# NOT SETTLED: an interval with no trades between two active ones could be omitted, left as NaN, or filled from the previous close with zero volume: which should it be?
