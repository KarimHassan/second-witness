import pytest

from freqtrade.configuration.timerange import TimeRange

# 2021-01-01 00:00 UTC = 1609459200; June 15 is 165 days later
# 1609459200 + 165 * 86400 + 43200 (noon) = 1623758400
JUNE_15_2021 = 1623758400
# 2023-01-01 00:00 UTC = 1672531200; March 23 is 31 + 28 + 22 = 81 days later
# 1672531200 + 81 * 86400 + 43200 (noon) = 1679572800
MARCH_23_2023 = 1679572800


@pytest.mark.parametrize(
    "startts, year",
    [
        (JUNE_15_2021, "2021"),  # 2021-06-15 12:00 UTC
        (MARCH_23_2023, "2023"),  # 2023-03-23 12:00 UTC
    ],
)
def test_start_fmt_is_string_containing_start_year(startts, year):
    result = TimeRange("date", None, startts, 0).start_fmt

    assert isinstance(result, str)
    assert year in result


@pytest.mark.parametrize(
    "startts, day",
    [
        (JUNE_15_2021, "15"),  # June 15
        (MARCH_23_2023, "23"),  # March 23
    ],
)
def test_start_fmt_contains_day_of_month(startts, day):
    assert day in TimeRange("date", None, startts, 0).start_fmt


def test_start_fmt_describes_start_not_stop():
    result = TimeRange("date", "date", JUNE_15_2021, MARCH_23_2023).start_fmt

    assert "2021" in result  # year of the start
    assert "2023" not in result  # year of the stop


def test_start_fmt_does_not_depend_on_stop():
    without_stop = TimeRange("date", None, JUNE_15_2021, 0)
    with_stop = TimeRange("date", "date", JUNE_15_2021, MARCH_23_2023)

    assert without_stop.start_fmt == with_stop.start_fmt


def test_start_fmt_differs_between_consecutive_days():
    first = TimeRange("date", None, JUNE_15_2021, 0)
    # 1623758400 + 86400 = 1623844800 (June 16)
    second = TimeRange("date", None, 1623844800, 0)

    assert first.start_fmt != second.start_fmt


def test_start_fmt_follows_subtract_start():
    timerange = TimeRange("date", None, JUNE_15_2021, 0)
    timerange.subtract_start(86400)
    # 1623758400 - 86400 = 1623672000 (June 14)
    expected = TimeRange("date", None, 1623672000, 0)

    assert timerange.start_fmt == expected.start_fmt


def test_start_fmt_is_same_for_copy():
    timerange = TimeRange("date", None, JUNE_15_2021, 0)

    assert timerange.copy().start_fmt == timerange.start_fmt


def test_start_fmt_does_not_modify_timerange():
    timerange = TimeRange("date", "date", JUNE_15_2021, MARCH_23_2023)

    first = timerange.start_fmt
    second = timerange.start_fmt

    assert first == second
    assert timerange.startts == JUNE_15_2021
    assert timerange.stopts == MARCH_23_2023

# NOT SETTLED: the string format and time zone are not stated; which date/time pattern should be returned, should it include the time of day, and is it in UTC?
# NOT SETTLED: the result for a timerange with no start (starttype None) is not stated; should it be an empty string, a placeholder such as "unbounded", or something else?
