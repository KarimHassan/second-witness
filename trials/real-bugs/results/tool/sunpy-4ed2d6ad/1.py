import pytest

from sunpy.net.scraper import Scraper
from sunpy.time import TimeRange

BASE = "https://example.com/data"


def _dirs(scraper, start, end):
    result = scraper.range(TimeRange(start, end))
    assert isinstance(result, list)
    assert all(isinstance(item, str) for item in result)
    # Trailing slashes and ordering are not documented, so neither is tested.
    return sorted(item.rstrip("/") for item in result)


def _expected(*suffixes):
    return sorted(f"{BASE}/{suffix}" for suffix in suffixes)


DAILY = BASE + "/{{year:4d}}/{{month:2d}}/{{day:2d}}/file_{{hour:2d}}{{minute:2d}}.fits"
MONTHLY = BASE + "/{{year:4d}}/{{month:2d}}/file_{{day:2d}}.fits"
YEARLY = BASE + "/{{year:4d}}/file_{{month:2d}}{{day:2d}}.fits"


def test_single_day():
    result = _dirs(Scraper(DAILY), "2020-05-10 03:00", "2020-05-10 20:00")
    # start and end are both on 10 May: 1 directory
    assert result == _expected("2020/05/10")


def test_consecutive_days():
    result = _dirs(Scraper(DAILY), "2020-05-10 03:00", "2020-05-12 20:00")
    # 12 - 10 + 1 = 3 days
    assert result == _expected("2020/05/10", "2020/05/11", "2020/05/12")


def test_end_time_of_day_earlier_than_start_time_of_day():
    result = _dirs(Scraper(DAILY), "2020-05-10 18:00", "2020-05-12 06:00")
    # only 36 hours long, but touches 10, 11 and 12 May
    assert result == _expected("2020/05/10", "2020/05/11", "2020/05/12")


def test_short_range_across_midnight():
    result = _dirs(Scraper(DAILY), "2020-05-10 23:50", "2020-05-11 00:10")
    # 20 minutes long, 10 min on each of two days
    assert result == _expected("2020/05/10", "2020/05/11")


def test_leap_day_included():
    result = _dirs(Scraper(DAILY), "2020-02-28 12:00", "2020-03-01 12:00")
    # 2020 is a leap year: 28 Feb, 29 Feb, 1 Mar
    assert result == _expected("2020/02/28", "2020/02/29", "2020/03/01")


def test_non_leap_year():
    result = _dirs(Scraper(DAILY), "2021-02-28 12:00", "2021-03-01 12:00")
    # 2021 is not a leap year: 28 Feb, 1 Mar
    assert result == _expected("2021/02/28", "2021/03/01")


def test_daily_across_year_boundary():
    result = _dirs(Scraper(DAILY), "2019-12-31 12:00", "2020-01-01 12:00")
    # last day of 2019, first day of 2020
    assert result == _expected("2019/12/31", "2020/01/01")


def test_monthly_directories():
    result = _dirs(Scraper(MONTHLY), "2021-01-31 12:00", "2021-03-01 12:00")
    # touches January (31st), all of February, March (1st)
    assert result == _expected("2021/01", "2021/02", "2021/03")


def test_monthly_end_day_earlier_than_start_day():
    result = _dirs(Scraper(MONTHLY), "2020-11-20", "2021-01-05 12:00")
    # months 11 and 12 of 2020, month 1 of 2021
    assert result == _expected("2020/11", "2020/12", "2021/01")


def test_monthly_range_within_one_month():
    result = _dirs(Scraper(MONTHLY), "2021-04-02", "2021-04-28")
    # April only
    assert result == _expected("2021/04")


def test_yearly_directories():
    result = _dirs(Scraper(YEARLY), "2019-12-31 12:00", "2021-01-01 12:00")
    # touches 2019, 2020 and 2021
    assert result == _expected("2019", "2020", "2021")


def test_yearly_end_month_earlier_than_start_month():
    result = _dirs(Scraper(YEARLY), "2018-10-15", "2020-02-15")
    # 2020 - 2018 + 1 = 3 years
    assert result == _expected("2018", "2019", "2020")


def test_hourly_directories():
    pattern = BASE + "/{{year:4d}}/{{month:2d}}/{{day:2d}}/{{hour:2d}}/file_{{minute:2d}}.fits"
    result = _dirs(Scraper(pattern), "2020-01-01 22:30", "2020-01-02 01:15")
    # hours 22 and 23 on 1 Jan, hours 00 and 01 on 2 Jan
    assert result == _expected("2020/01/01/22", "2020/01/01/23",
                               "2020/01/02/00", "2020/01/02/01")


def test_day_of_year_directories():
    pattern = BASE + "/{{year:4d}}/{{day_of_year:3d}}/file.fits"
    result = _dirs(Scraper(pattern), "2020-02-28 12:00", "2020-03-01 12:00")
    # 28 Feb = 31 + 28 = day 59; 29 Feb = 60; 1 Mar = 61
    assert result == _expected("2020/059", "2020/060", "2020/061")


def test_kwargs_substituted_in_directories():
    pattern = BASE + "/{instrument}/{{year:4d}}/{{month:2d}}/{{day:2d}}/{instrument}.fits"
    result = _dirs(Scraper(pattern, instrument="swap"), "2020-05-10 12:00", "2020-05-11 12:00")
    # {instrument} -> swap; days 10 and 11
    assert result == _expected("swap/2020/05/10", "swap/2020/05/11")


def test_directory_without_date_fields():
    pattern = BASE + "/static/file_{{year:4d}}{{month:2d}}{{day:2d}}.fits"
    result = _dirs(Scraper(pattern), "2020-05-10", "2020-05-20")
    # the date is only in the file name, so there is one directory
    assert result == _expected("static")


@pytest.mark.parametrize("days", [7, 31])
def test_number_of_daily_directories(days):
    result = _dirs(Scraper(DAILY), "2021-01-01 12:00", f"2021-01-{days:02d} 13:00")
    # 1 Jan through `days` Jan inclusive = `days` directories
    assert result == _expected(*[f"2021/01/{day:02d}" for day in range(1, days + 1)])


# LOOKS WRONG: the class example uses {{month:2d}} between hour and second (datetime_pattern `%H%m%S`), I would expect {{minute:2d}} and `%H%M%S`, since month is not the minute of the hour.
# LOOKS WRONG: kwargs are "ignored if ``regex`` is `True`", but the signature `__init__(self, format, **kwargs)` has no `regex` parameter, so the statement appears outdated.
# LOOKS WRONG: `format` is said to default to `None`, but the signature gives it no default, so I would expect it to be documented as required.
# LOOKS WRONG: the `now` attribute is typed `datetime.datetime`, but it is described and shown as the pattern filled with the current time, so I would expect `str`.
# NOT SETTLED: the form of each returned directory is not stated; should every string returned by `range` end with a trailing slash?
