from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freqtrade.configuration import TimeRange
from freqtrade.data.history.datahandlers import get_datahandler
from freqtrade.data.history.history_utils import load_data
from freqtrade.enums import CandleType
from freqtrade.exceptions import OperationalException

PAIR = "ETH/BTC"
OTHER = "XRP/BTC"
T0 = 1704067200  # 2024-01-01 00:00:00 UTC, in seconds
STEP = 300  # 5m = 5 * 60 s
COLS = ["open", "high", "low", "close", "volume"]


def make_candles(indices, base=100.0):
    """Candle i opens at T0 + i * STEP and has prices derived from i."""
    idx = np.array(list(indices))
    return pd.DataFrame(
        {
            "date": pd.to_datetime(T0 + idx * STEP, unit="s", utc=True).as_unit("ms"),
            "open": base + idx,
            "high": base + idx + 2.0,
            "low": base + idx - 2.0,
            "close": base + idx + 1.0,
            "volume": 10.0 + idx,
        }
    )


def store(datadir: Path, pair, data, data_format="feather", candle_type=CandleType.SPOT):
    handler = get_datahandler(datadir, data_format)
    handler.ohlcv_store(pair, "5m", data=data, candle_type=candle_type)


def ts(i):
    return pd.Timestamp(T0 + i * STEP, unit="s", tz="UTC")


def assert_candles(result, expected):
    assert list(result["date"]) == list(expected["date"])
    np.testing.assert_allclose(
        result[COLS].to_numpy(dtype=float), expected[COLS].to_numpy(dtype=float)
    )


def test_returns_dict_with_each_pair_and_its_own_data(tmp_path):
    first = make_candles(range(6), base=100.0)
    second = make_candles(range(4), base=500.0)
    store(tmp_path, PAIR, first)
    store(tmp_path, OTHER, second)

    result = load_data(tmp_path, "5m", [PAIR, OTHER])

    assert isinstance(result, dict)
    assert set(result) == {PAIR, OTHER}
    assert_candles(result[PAIR], first)  # 6 stored candles
    assert_candles(result[OTHER], second)  # 4 stored candles


def test_only_requested_pairs_are_loaded(tmp_path):
    store(tmp_path, PAIR, make_candles(range(5)))
    store(tmp_path, OTHER, make_candles(range(5)))

    result = load_data(tmp_path, "5m", [PAIR])

    assert set(result) == {PAIR}


def test_json_data_format(tmp_path):
    data = make_candles(range(6))
    store(tmp_path, PAIR, data, data_format="json")

    result = load_data(tmp_path, "5m", [PAIR], data_format="json")

    assert_candles(result[PAIR], data)


def test_futures_candle_type(tmp_path):
    spot = make_candles(range(5), base=100.0)
    futures = make_candles(range(5), base=900.0)
    pair = "ETH/USDT:USDT"
    store(tmp_path, pair, spot, candle_type=CandleType.SPOT)
    store(tmp_path, pair, futures, candle_type=CandleType.FUTURES)

    result = load_data(tmp_path, "5m", [pair], candle_type=CandleType.FUTURES)

    assert_candles(result[pair], futures)


def test_missing_candles_are_filled_by_default(tmp_path):
    data = make_candles([0, 1, 4, 5])
    store(tmp_path, PAIR, data)

    df = load_data(tmp_path, "5m", [PAIR])[PAIR]

    # continuous 5m grid from candle 0 to 5: 6 rows, 2 and 3 added
    assert list(df["date"]) == [ts(i) for i in range(6)]
    filled = df[df["date"].isin([ts(2), ts(3)])]
    # "No action" candle: nothing traded, price does not move
    np.testing.assert_allclose(filled["volume"], [0.0, 0.0])
    for col in ["high", "low", "close"]:
        np.testing.assert_allclose(filled[col], filled["open"])
    # original candles are unchanged
    assert_candles(df[df["date"].isin(data["date"])], data)


def test_fill_up_missing_false_keeps_gaps(tmp_path):
    data = make_candles([0, 1, 4, 5])
    store(tmp_path, PAIR, data)

    df = load_data(tmp_path, "5m", [PAIR], fill_up_missing=False)[PAIR]

    assert_candles(df, data)  # 4 stored rows, no additions


def test_timerange_limits_both_ends(tmp_path):
    data = make_candles(range(20))
    store(tmp_path, PAIR, data)
    # from 60 s before candle 5 to 60 s after candle 12
    timerange = TimeRange("date", "date", T0 + 5 * STEP - 60, T0 + 12 * STEP + 60)

    df = load_data(tmp_path, "5m", [PAIR], timerange=timerange)[PAIR]

    # candles 5..12 inclusive: 12 - 5 + 1 = 8 rows
    assert_candles(df, data.iloc[5:13])


def test_startup_candles_extend_the_start(tmp_path):
    data = make_candles(range(20))
    store(tmp_path, PAIR, data)
    # 1 s before candle 10, to 1 s after candle 15
    timerange = TimeRange("date", "date", T0 + 10 * STEP - 1, T0 + 15 * STEP + 1)

    df = load_data(tmp_path, "5m", [PAIR], timerange=timerange, startup_candles=3)[PAIR]

    # first candle = 10 - 3 = 7; last = 15; 15 - 7 + 1 = 9 rows
    assert_candles(df, data.iloc[7:16])


def test_startup_candles_without_timerange_returns_all_data(tmp_path):
    data = make_candles(range(10))
    store(tmp_path, PAIR, data)

    df = load_data(tmp_path, "5m", [PAIR], startup_candles=3)[PAIR]

    assert_candles(df, data)  # no period limit, so all 10 candles


def test_fail_without_data_raises(tmp_path):
    with pytest.raises(OperationalException):
        load_data(tmp_path, "5m", [PAIR], fail_without_data=True)


def test_fail_without_data_does_not_raise_when_data_exists(tmp_path):
    data = make_candles(range(5))
    store(tmp_path, PAIR, data)

    result = load_data(tmp_path, "5m", [PAIR], fail_without_data=True)

    assert_candles(result[PAIR], data)


# LOOKS WRONG: data_format "Defaults to json", but the signature default is 'feather'; I would expect the documentation to say feather.
# LOOKS WRONG: user_futures_funding_rate is in the signature but has no :param: entry; I would expect its meaning and unit to be documented, since it may affect the returned data.
# NOT SETTLED: the price of a filled "No action" candle is not defined. Should open, high, low and close equal the previous close or some other value?
# NOT SETTLED: with fail_without_data=True and data for only some pairs, should it raise, or return the pairs that were found?
