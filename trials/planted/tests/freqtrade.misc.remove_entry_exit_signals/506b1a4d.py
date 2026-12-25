import numpy as np
import pandas as pd
import pytest

from freqtrade.misc import remove_entry_exit_signals


# The documentation does not name the signal columns. These are the names used
# by freqtrade's strategy interface.
SIGNALS = ["enter_long", "exit_long", "enter_short", "exit_short"]
MARKET = ["date", "open", "high", "low", "close", "volume"]


def make_market():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC"),
            "open": [10.0, 11.0, 12.0, 13.0],
            "high": [11.5, 12.5, 13.5, 14.5],
            "low": [9.5, 10.5, 11.5, 12.5],
            "close": [11.0, 12.0, 13.0, 14.0],
            "volume": [100.0, 200.0, 300.0, 400.0],
        }
    )


def make_signals():
    df = make_market()
    df["enter_long"] = [1, 0, 1, 0]
    df["exit_long"] = [0, 1, 0, 1]
    df["enter_short"] = [0, 1, 1, 0]
    df["exit_short"] = [1, 0, 0, 1]
    return df


def apply(df):
    # The documentation does not say whether the input is modified or a new
    # DataFrame is returned, so accept either.
    result = remove_entry_exit_signals(df)
    return df if result is None else result


def assert_no_signal(df, column):
    # A removed signal may be a dropped column, a missing value or 0/False.
    if column in df.columns:
        active = [value for value in df[column] if not pd.isna(value) and value != 0]
        assert active == []  # every signal removed, so 0 active rows


@pytest.mark.parametrize("column", SIGNALS)
def test_removes_each_signal(column):
    out = apply(make_signals())
    assert_no_signal(out, column)  # 2 active rows before, 2 - 2 = 0 after


@pytest.mark.parametrize("column", SIGNALS)
def test_removes_signal_present_on_every_row(column):
    df = make_market()
    df[column] = np.ones(len(df), dtype=int)
    out = apply(df)
    assert_no_signal(out, column)  # 4 active rows before, 4 - 4 = 0 after


def test_market_data_is_unchanged():
    out = apply(make_signals())
    # Only signals are removed: all 6 market columns keep their original values.
    pd.testing.assert_frame_equal(out[MARKET], make_market())


def test_row_count_and_index_are_kept():
    df = make_signals()
    df.index = [5, 8, 13, 21]
    out = apply(df)
    assert len(out) == 4  # 4 rows in, 0 rows removed: 4 - 0 = 4
    assert list(out.index) == [5, 8, 13, 21]  # same labels as the input


def test_unrelated_column_is_unchanged():
    df = make_signals()
    df["rsi"] = [30.0, 45.0, 60.0, 75.0]
    out = apply(df)
    assert out["rsi"].tolist() == [30.0, 45.0, 60.0, 75.0]  # not a signal


def test_dataframe_without_signals_keeps_market_data():
    out = apply(make_market())
    # There is nothing to remove, so the market data equals the input.
    pd.testing.assert_frame_equal(out[MARKET], make_market())
    for column in SIGNALS:
        assert_no_signal(out, column)  # 0 active rows before and after


def test_calling_twice_leaves_no_signals():
    out = apply(apply(make_signals()))
    for column in SIGNALS:
        assert_no_signal(out, column)  # 0 active after the first call, still 0
    pd.testing.assert_frame_equal(out[MARKET], make_market())


# NOT SETTLED: "Remove" and no stated return value; should signal columns be dropped or reset (to what value), and is the input modified in place, returned, or both?
# NOT SETTLED: the signal columns are not named; do "Entry and Exit signals" include enter_tag and exit_tag, or legacy buy and sell columns?
