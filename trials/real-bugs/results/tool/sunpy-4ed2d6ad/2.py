import pytest

from sunpy.net.scraper import Scraper
from sunpy.time import TimeRange

BASE = "https://example.com/data"
DAILY = BASE + "/{{year:4d}}/{{month:2d}}/{{day:2d}}/file_{{year:4d}}{{month:2d}}{{day:2d}}.fits"
MONTHLY = BASE + "/{{year:4d}}/{{month:2d}}/file_{{year:4d}}{{month:2d}}{{day:2d}}.fits"
YEARLY = BASE + "/{{year:4d}}/file_{{year:4d}}{{month:2d}}{{day:2d}}.fits"
HOURLY = (BASE + "/{{year:4d}}/{{month:2d}}/{{day:2d}}/{{hour:2d}}/"
          "file_{{hour:2d}}{{minute:2d}}.fits")


def directories(pattern, start, end, **kwargs):
    result = Scraper(format=pattern, **kwargs).range(TimeRange(start, end))
    assert isinstance(result, list)
    assert all(isinstance(item, str) for item in result)
    # The documentation does not specify trailing slashes or ordering.
    return {item.rstrip("/") for item in result}


def test_daily_directories_over_several_days():
    result = directories(DAILY, "2020-01-01 00:00", "2020-01-03 12:00")
    # Days touched: 1, 2, 3 January
    assert result == {BASE + "/2020/01/01", BASE + "/2020/01/02", BASE + "/2020/01/03"}


def test_range_within_one_day_gives_one_directory():
    result = directories(DAILY, "2020-05-10 03:00", "2020-05-10 18:00")
    # Only 10 May is touched
    assert result == {BASE + "/2020/05/10"}


def test_short_range_crossing_midnight_gives_both_days():
    result = directories(DAILY, "2020-01-01 23:00", "2020-01-02 01:00")
    # 2 hours long, but touches 1 January and 2 January
    assert result == {BASE + "/2020/01/01", BASE + "/2020/01/02"}


@pytest.mark.parametrize(
    "start, end, days",
    [
        # 2020 is a leap year: 28 Feb, 29 Feb, 1 Mar
        ("2020-02-28 12:00", "2020-03-01 12:00", ["2020/02/28", "2020/02/29", "2020/03/01"]),
        # 2019 is not a leap year: 28 Feb, 1 Mar
        ("2019-02-28 12:00", "2019-03-01 12:00", ["2019/02/28", "2019/03/01"]),
        # Year boundary: 31 Dec 2019, 1 Jan 2020
        ("2019-12-31 12:00", "2020-01-01 12:00", ["2019/12/31", "2020/01/01"]),
    ],
)
def test_daily_directories_across_calendar_boundaries(start, end, days):
    assert directories(DAILY, start, end) == {f"{BASE}/{day}" for day in days}


def test_monthly_directories_include_partially_covered_months():
    result = directories(MONTHLY, "2019-11-15", "2020-02-10")
    # Months touched: Nov 2019, Dec 2019, Jan 2020, Feb 2020
    assert result == {BASE + "/2019/11", BASE + "/2019/12",
                      BASE + "/2020/01", BASE + "/2020/02"}


def test_yearly_directories_include_partially_covered_years():
    result = directories(YEARLY, "2018-06-01", "2020-03-01")
    # Years touched: 2018, 2019, 2020
    assert result == {BASE + "/2018", BASE + "/2019", BASE + "/2020"}


def test_hourly_directories_across_midnight():
    result = directories(HOURLY, "2020-01-01 22:15", "2020-01-02 01:45")
    # Hours touched: 22 and 23 on 1 January, 00 and 01 on 2 January
    assert result == {BASE + "/2020/01/01/22", BASE + "/2020/01/01/23",
                      BASE + "/2020/01/02/00", BASE + "/2020/01/02/01"}


def test_keyword_values_are_substituted_in_directories():
    pattern = BASE + "/{instrument}/{{year:4d}}/{{month:2d}}/file_{{day:2d}}.fits"
    result = directories(pattern, "2020-04-10", "2020-05-10", instrument="swap")
    # Months touched: April, May
    assert result == {BASE + "/swap/2020/04", BASE + "/swap/2020/05"}


def test_dates_only_in_filename_give_the_single_fixed_directory():
    pattern = BASE + "/file_{{year:4d}}{{month:2d}}{{day:2d}}.fits"
    result = directories(pattern, "2020-01-01", "2020-01-05")
    # Every date shares the one directory
    assert result == {BASE}


def test_local_file_uri_pattern():
    pattern = "file:///archive/{{year:4d}}/{{month:2d}}/file_{{day:2d}}.fits"
    result = directories(pattern, "2020-07-15", "2020-08-15")
    # Months touched: July, August
    assert result == {"file:///archive/2020/07", "file:///archive/2020/08"}


# LOOKS WRONG: the class example uses {{month:2d}} between hour and second (shown as %H%m%S), I would expect {{minute:2d}} and %H%M%S, because month would repeat 12 where the sample `now` output shows minute 24.
# LOOKS WRONG: `kwargs` is said to be ignored if `regex` is True, but I would expect no mention of it, because the constructor signature shows no `regex` parameter.
# NOT SETTLED: the form of each returned directory is not stated; should every entry end with a trailing "/"?
# NOT SETTLED: the ordering of the returned list is not stated; is it guaranteed to be chronological?
