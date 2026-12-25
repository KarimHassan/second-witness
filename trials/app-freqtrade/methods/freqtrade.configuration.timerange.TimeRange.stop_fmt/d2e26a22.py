import pytest

from freqtrade.configuration.timerange import TimeRange

# 2021-01-01 00:00 UTC = 1609459200; June 15 is day 166 of 2021
JUN_15_2021_NOON = 1623758400  # 1609459200 + 165*86400 + 43200
# 2019-01-01 00:00 UTC = 1546300800; June 15 is day 166 of 2019
JUN_15_2019_NOON = 1560600000  # 1546300800 + 165*86400 + 43200


def make_stop(stopts):
    return TimeRange(None, "date", 0, stopts)


def test_stop_fmt_returns_non_empty_string():
    result = make_stop(JUN_15_2021_NOON).stop_fmt
    assert isinstance(result, str)
    assert result  # a representation of a set date has at least one character


@pytest.mark.parametrize(
    "stopts, year",
    [
        (JUN_15_2021_NOON, "2021"),  # mid-June 2021, same year in every time zone
        (JUN_15_2019_NOON, "2019"),  # mid-June 2019, same year in every time zone
    ],
)
def test_stop_fmt_shows_year_of_stop_date(stopts, year):
    assert year in make_stop(stopts).stop_fmt


def test_stop_fmt_distinguishes_consecutive_days():
    first = make_stop(JUN_15_2021_NOON).stop_fmt
    # 1623758400 + 86400 = 1623844800, which is 2021-06-16 12:00 UTC
    second = make_stop(1623844800).stop_fmt
    assert first != second


def test_stop_fmt_is_equal_for_equal_stop_dates():
    assert make_stop(JUN_15_2021_NOON).stop_fmt == make_stop(JUN_15_2021_NOON).stop_fmt


def test_stop_fmt_does_not_depend_on_start_date():
    stop_only = make_stop(JUN_15_2021_NOON)
    both = TimeRange("date", "date", JUN_15_2019_NOON, JUN_15_2021_NOON)
    assert both.stop_fmt == stop_only.stop_fmt


def test_stop_fmt_follows_stop_not_start():
    timerange = TimeRange("date", "date", JUN_15_2019_NOON, JUN_15_2021_NOON)
    result = timerange.stop_fmt
    assert "2021" in result  # year of the stop date
    assert "2019" not in result  # year of the start date


def test_stop_fmt_does_not_modify_timerange():
    timerange = TimeRange("date", "date", JUN_15_2019_NOON, JUN_15_2021_NOON)
    timerange.stop_fmt
    assert timerange.starttype == "date"
    assert timerange.stoptype == "date"
    assert timerange.startts == JUN_15_2019_NOON
    assert timerange.stopts == JUN_15_2021_NOON


# NOT SETTLED: The string format and time zone are not stated; which date/time pattern should stop_fmt use, and is it expressed in UTC?
# NOT SETTLED: The result for an unset stop date (stoptype None) is not stated; should stop_fmt return an empty string, a placeholder or something else?
