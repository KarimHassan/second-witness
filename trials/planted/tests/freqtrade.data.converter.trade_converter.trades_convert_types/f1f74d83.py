import numpy as np
import pytest
from pandas import DataFrame
from pandas.api.types import is_datetime64_any_dtype

from freqtrade.data.converter.trade_converter import trades_convert_types


def make_trades(timestamps=None, price=None, amount=None, cost=None):
    # The docstring does not list the input columns. These are the fields of a trade record.
    return DataFrame(
        {
            "timestamp": timestamps or [1_700_000_000_000, 1_700_000_060_000, 1_700_003_600_000],
            "id": ["a1", "a2", "a3"],
            "type": ["limit", "market", "limit"],
            "side": ["buy", "sell", "buy"],
            "price": price or [100.5, 101.0, 99.25],
            "amount": amount or [2.0, 0.5, 4.0],
            # 100.5*2.0 = 201.0; 101.0*0.5 = 50.5; 99.25*4.0 = 397.0
            "cost": cost or [201.0, 50.5, 397.0],
        }
    )


def test_returns_dataframe_with_same_number_of_rows():
    result = trades_convert_types(make_trades())

    assert isinstance(result, DataFrame)
    # 3 input trades -> 3 output trades
    assert len(result) == 3


def test_adds_date_column_with_datetime_dtype():
    result = trades_convert_types(make_trades())

    assert "date" in result.columns
    assert is_datetime64_any_dtype(result["date"])
    # 3 valid timestamps -> 0 missing dates
    assert result["date"].isna().sum() == 0


def test_keeps_original_columns():
    result = trades_convert_types(make_trades())

    expected = {"timestamp", "id", "type", "side", "price", "amount", "cost"}
    assert expected.issubset(result.columns)


def test_later_timestamps_give_later_dates():
    result = trades_convert_types(make_trades())
    dates = result["date"]

    # timestamps increase from row 0 to row 1 to row 2, so dates must too
    assert dates.iloc[0] < dates.iloc[1] < dates.iloc[2]


def test_equal_timestamps_give_equal_dates():
    ts = [1_700_000_000_000, 1_700_000_000_000, 1_700_000_060_000]
    result = trades_convert_types(make_trades(timestamps=ts))
    dates = result["date"]

    assert dates.iloc[0] == dates.iloc[1]
    assert dates.iloc[1] < dates.iloc[2]


def test_preserves_numeric_values():
    result = trades_convert_types(make_trades())

    # A type conversion must not change the values
    np.testing.assert_allclose(result["price"].astype(float), [100.5, 101.0, 99.25])
    np.testing.assert_allclose(result["amount"].astype(float), [2.0, 0.5, 4.0])
    # 100.5*2.0 = 201.0; 101.0*0.5 = 50.5; 99.25*4.0 = 397.0
    np.testing.assert_allclose(result["cost"].astype(float), [201.0, 50.5, 397.0])


def test_integer_inputs_keep_their_values():
    trades = make_trades(price=[100, 101, 99], amount=[2, 1, 4], cost=[200, 101, 396])
    result = trades_convert_types(trades)

    np.testing.assert_allclose(result["price"].astype(float), [100.0, 101.0, 99.0])
    np.testing.assert_allclose(result["amount"].astype(float), [2.0, 1.0, 4.0])
    # 100*2 = 200; 101*1 = 101; 99*4 = 396
    np.testing.assert_allclose(result["cost"].astype(float), [200.0, 101.0, 396.0])


def test_preserves_text_values_and_row_order():
    result = trades_convert_types(make_trades())

    assert list(result["id"]) == ["a1", "a2", "a3"]
    assert list(result["type"]) == ["limit", "market", "limit"]
    assert list(result["side"]) == ["buy", "sell", "buy"]


# NOT SETTLED: the docstring names no target dtypes, so which dtype should each column (timestamp, id, type, side, price, amount, cost) have after conversion?
# NOT SETTLED: the source, unit and timezone of 'date' are unstated, so is it derived from 'timestamp' in milliseconds or seconds, and is it UTC-aware or naive?
