import numpy as np
import pandas as pd
import pytest

import janitor.timeseries
from janitor.timeseries import fill_missing_timestamps


def _frame(stamps, values):
    return pd.DataFrame(
        {"value": np.array(values, dtype=float)},
        index=pd.DatetimeIndex(stamps),
    )


def _check(result, expected):
    pd.testing.assert_frame_equal(result, expected, check_freq=False)


def test_fills_single_hourly_gap_with_nan_row():
    df = _frame(["2021-01-01 00:00", "2021-01-01 02:00"], [1, 3])
    result = fill_missing_timestamps(df, frequency="1h")
    # 00:00 to 02:00 hourly = 2 / 1 + 1 = 3 rows; 01:00 is new
    expected = _frame(
        ["2021-01-01 00:00", "2021-01-01 01:00", "2021-01-01 02:00"],
        [1, np.nan, 3],
    )
    _check(result, expected)


def test_fills_several_daily_gaps_across_leap_day():
    df = _frame(["2020-02-27", "2020-03-01", "2020-03-03"], [10, 20, 30])
    result = fill_missing_timestamps(df, frequency="1D")
    # Feb 27, 28, 29, Mar 1, 2, 3 = 6 rows (2020 is a leap year)
    expected = _frame(
        [
            "2020-02-27",
            "2020-02-28",
            "2020-02-29",
            "2020-03-01",
            "2020-03-02",
            "2020-03-03",
        ],
        [10, np.nan, np.nan, 20, np.nan, 30],
    )
    _check(result, expected)


def test_fills_quarter_hour_gaps():
    df = _frame(["2021-05-05 23:30", "2021-05-06 00:15"], [5, 8])
    result = fill_missing_timestamps(df, frequency="15min")
    # 45 minutes / 15 + 1 = 4 rows: 23:30, 23:45, 00:00, 00:15
    expected = _frame(
        [
            "2021-05-05 23:30",
            "2021-05-05 23:45",
            "2021-05-06 00:00",
            "2021-05-06 00:15",
        ],
        [5, np.nan, np.nan, 8],
    )
    _check(result, expected)


def test_fills_month_start_gaps():
    df = _frame(["2021-11-01", "2022-02-01"], [1, 4])
    result = fill_missing_timestamps(df, frequency="MS")
    # month starts Nov, Dec, Jan, Feb = 4 rows
    expected = _frame(
        ["2021-11-01", "2021-12-01", "2022-01-01", "2022-02-01"],
        [1, np.nan, np.nan, 4],
    )
    _check(result, expected)


def test_complete_data_is_returned_unmodified():
    df = _frame(["2021-01-01", "2021-01-02", "2021-01-03"], [1, 2, 3])
    original = df.copy()
    result = fill_missing_timestamps(df, frequency="1D")
    _check(result, original)


def test_complete_unsorted_data_is_returned_unmodified():
    df = _frame(["2021-01-03", "2021-01-01", "2021-01-02"], [3, 1, 2])
    original = df.copy()
    result = fill_missing_timestamps(df, frequency="1D")
    # no day between Jan 1 and Jan 3 is missing, so nothing may change
    _check(result, original)


def test_unsorted_data_with_gap_gives_contiguous_datetimes():
    df = _frame(["2021-01-04", "2021-01-01", "2021-01-02"], [4, 1, 2])
    result = fill_missing_timestamps(df, frequency="1D")
    # Jan 1 to Jan 4 = 4 contiguous days; Jan 3 is new
    expected = _frame(
        ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-04"],
        [1, 2, np.nan, 4],
    )
    _check(result, expected)


def test_first_time_stamp_extends_start():
    df = _frame(["2021-01-03", "2021-01-04"], [3, 4])
    result = fill_missing_timestamps(
        df, frequency="1D", first_time_stamp=pd.Timestamp("2021-01-01")
    )
    # start Jan 1, end defaults to max Jan 4: 4 rows
    expected = _frame(
        ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-04"],
        [np.nan, np.nan, 3, 4],
    )
    _check(result, expected)


def test_last_time_stamp_extends_end():
    df = _frame(["2021-01-01", "2021-01-02"], [1, 2])
    result = fill_missing_timestamps(
        df, frequency="1D", last_time_stamp=pd.Timestamp("2021-01-04")
    )
    # start defaults to min Jan 1, end Jan 4: 4 rows
    expected = _frame(
        ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-04"],
        [1, 2, np.nan, np.nan],
    )
    _check(result, expected)


def test_both_bounds_extend_range():
    df = _frame(["2021-01-01 02:00"], [7])
    result = fill_missing_timestamps(
        df,
        frequency="1h",
        first_time_stamp=pd.Timestamp("2021-01-01 00:00"),
        last_time_stamp=pd.Timestamp("2021-01-01 04:00"),
    )
    # 4 hours / 1 h + 1 = 5 rows; only 02:00 has data
    expected = _frame(
        [
            "2021-01-01 00:00",
            "2021-01-01 01:00",
            "2021-01-01 02:00",
            "2021-01-01 03:00",
            "2021-01-01 04:00",
        ],
        [np.nan, np.nan, 7, np.nan, np.nan],
    )
    _check(result, expected)


def test_multiple_columns_stay_aligned():
    df = pd.DataFrame(
        {"a": [1.0, 3.0], "b": ["x", "z"]},
        index=pd.DatetimeIndex(["2021-01-01", "2021-01-03"]),
    )
    result = fill_missing_timestamps(df, frequency="1D")
    # Jan 1, 2, 3 = 3 rows; Jan 2 is missing in every column
    assert list(result.index) == list(
        pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-03"])
    )
    assert list(result.columns) == ["a", "b"]
    assert result.iloc[0].tolist() == [1.0, "x"]
    assert result.iloc[1].isna().all()
    assert result.iloc[2].tolist() == [3.0, "z"]


def test_method_chaining_matches_documented_usage():
    df = _frame(["2021-01-01 00:00", "2021-01-01 02:00"], [1, 3])
    result = df.fill_missing_timestamps(frequency="1h")
    # 00:00, 01:00, 02:00 = 3 rows
    expected = _frame(
        ["2021-01-01 00:00", "2021-01-01 01:00", "2021-01-01 02:00"],
        [1, np.nan, 3],
    )
    _check(result, expected)


# LOOKS WRONG: the defaults are taken from "the minimum/maximum value in `time_series`", I would expect "in the DataFrame's DatetimeIndex", because no `time_series` argument exists in the signature.

# NOT SETTLED: existing rows that fall between grid points or outside a supplied first/last timestamp, should they be kept or dropped?
