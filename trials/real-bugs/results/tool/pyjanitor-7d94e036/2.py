import numpy as np
import pandas as pd
import pytest

from janitor.timeseries import fill_missing_timestamps


def make_frame(stamps, values):
    return pd.DataFrame(
        {"value": np.array(values, dtype=float)},
        index=pd.DatetimeIndex(stamps),
    )


def check(result, expected):
    pd.testing.assert_frame_equal(
        result,
        expected,
        check_freq=False,
        check_index_type=False,
        check_names=False,
    )


def test_fills_single_hourly_gap():
    df = make_frame(["2021-01-01 00:00", "2021-01-01 01:00", "2021-01-01 03:00"], [1, 2, 4])
    result = fill_missing_timestamps(df, frequency="1h")
    # 00:00 to 03:00 hourly is 3 steps + 1 = 4 rows; 02:00 is new, so NaN
    expected = make_frame(
        ["2021-01-01 00:00", "2021-01-01 01:00", "2021-01-01 02:00", "2021-01-01 03:00"],
        [1, 2, np.nan, 4],
    )
    check(result, expected)


def test_fills_several_daily_gaps_across_leap_day():
    df = make_frame(["2020-02-27", "2020-03-01", "2020-03-03"], [10, 20, 30])
    result = fill_missing_timestamps(df, frequency="1D")
    # Feb 27, 28, 29, Mar 1, 2, 3 = 6 rows (2020 is a leap year)
    expected = make_frame(
        ["2020-02-27", "2020-02-28", "2020-02-29", "2020-03-01", "2020-03-02", "2020-03-03"],
        [10, np.nan, np.nan, 20, np.nan, 30],
    )
    check(result, expected)


def test_fills_fifteen_minute_gaps():
    df = make_frame(["2021-05-05 10:00", "2021-05-05 11:00"], [5, 9])
    result = fill_missing_timestamps(df, frequency="15min")
    # 60 min / 15 min = 4 steps + 1 = 5 rows
    expected = make_frame(
        [
            "2021-05-05 10:00",
            "2021-05-05 10:15",
            "2021-05-05 10:30",
            "2021-05-05 10:45",
            "2021-05-05 11:00",
        ],
        [5, np.nan, np.nan, np.nan, 9],
    )
    check(result, expected)


def test_complete_frame_is_returned_unmodified():
    df = make_frame(["2021-01-01", "2021-01-02", "2021-01-03"], [1, 2, 3])
    original = df.copy()
    result = fill_missing_timestamps(df, frequency="1D")
    # 3 daily stamps span 2 days: 2 + 1 = 3 rows, none missing
    check(result, original)


def test_complete_unsorted_frame_is_returned_unmodified():
    df = make_frame(["2021-01-03", "2021-01-01", "2021-01-02"], [3, 1, 2])
    original = df.copy()
    result = fill_missing_timestamps(df, frequency="1D")
    # Jan 1, 2, 3 are all present, so nothing is missing
    check(result, original)


def test_unsorted_frame_with_gap_keeps_values_with_their_timestamps():
    df = make_frame(["2021-01-04", "2021-01-01", "2021-01-02"], [4, 1, 2])
    result = fill_missing_timestamps(df, frequency="1D")
    # Jan 1 to Jan 4 = 4 rows; Jan 3 is new
    expected = make_frame(
        ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-04"],
        [1, 2, np.nan, 4],
    )
    check(result.sort_index(), expected)


def test_first_time_stamp_before_data_extends_start():
    df = make_frame(["2021-01-03", "2021-01-04"], [3, 4])
    result = fill_missing_timestamps(
        df, frequency="1D", first_time_stamp=pd.Timestamp("2021-01-01")
    )
    # start Jan 1, end defaults to the max Jan 4: 4 rows
    expected = make_frame(
        ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-04"],
        [np.nan, np.nan, 3, 4],
    )
    check(result, expected)


def test_last_time_stamp_after_data_extends_end():
    df = make_frame(["2021-01-01", "2021-01-02"], [1, 2])
    result = fill_missing_timestamps(
        df, frequency="1D", last_time_stamp=pd.Timestamp("2021-01-04")
    )
    # start defaults to the min Jan 1, end Jan 4: 4 rows
    expected = make_frame(
        ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-04"],
        [1, 2, np.nan, np.nan],
    )
    check(result, expected)


def test_both_bounds_outside_data_extend_both_ends():
    df = make_frame(["2021-01-01 02:00"], [7])
    result = fill_missing_timestamps(
        df,
        frequency="1h",
        first_time_stamp=pd.Timestamp("2021-01-01 00:00"),
        last_time_stamp=pd.Timestamp("2021-01-01 04:00"),
    )
    # 00:00 to 04:00 hourly = 4 steps + 1 = 5 rows; only 02:00 has data
    expected = make_frame(
        [f"2021-01-01 0{hour}:00" for hour in range(5)],
        [np.nan, np.nan, 7, np.nan, np.nan],
    )
    check(result, expected)


def test_multiple_columns_are_preserved():
    df = pd.DataFrame(
        {"a": [1.0, 3.0], "b": ["x", "z"]},
        index=pd.DatetimeIndex(["2021-01-01", "2021-01-03"]),
    )
    result = fill_missing_timestamps(df, frequency="1D")
    # Jan 1 to Jan 3 = 3 rows; Jan 2 is missing in every column
    assert list(result.columns) == ["a", "b"]
    assert list(result.index) == list(pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-03"]))
    assert result.loc["2021-01-01"].tolist() == [1.0, "x"]
    assert result.loc["2021-01-02"].isna().all()
    assert result.loc["2021-01-03"].tolist() == [3.0, "z"]


def test_input_frame_is_not_mutated():
    df = make_frame(["2021-01-01", "2021-01-03"], [1, 3])
    original = df.copy()
    fill_missing_timestamps(df, frequency="1D")
    check(df, original)


def test_method_chaining_matches_functional_usage():
    df = make_frame(["2021-01-01", "2021-01-03"], [1, 3])
    result = df.fill_missing_timestamps(frequency="1D")
    # Jan 1 to Jan 3 = 3 rows; Jan 2 is new
    expected = make_frame(["2021-01-01", "2021-01-02", "2021-01-03"], [1, np.nan, 3])
    check(result, expected)


# LOOKS WRONG: the defaults are described as the minimum and maximum of `time_series`, but I would expect the timestamps of `df`, since the signature has no `time_series` parameter.
# NOT SETTLED: rows lying before `first_time_stamp` or after `last_time_stamp` could be dropped or kept; should the bounds trim the data or only extend it?
# NOT SETTLED: a timestamp off the frequency grid (e.g. 01:30 with "1h" starting at 00:00) could be dropped, kept, or rejected; what should happen to it?
