import pytest
import numpy as np

from freqtrade.configuration.timerange import TimeRange

# The time zone of date strings is not documented, so absolute values of parsed
# dates are only checked to lie within 14 h (the largest UTC offset) of the UTC value.
MAX_OFFSET = 14 * 3600  # 14 * 3600 = 50400

JAN15 = 1610668800  # 2021-01-01 (1609459200) + 14 * 86400
JAN20 = 1611100800  # 2021-01-01 (1609459200) + 19 * 86400


def assert_near_utc(actual, expected_utc):
    assert np.abs(actual - expected_utc) <= MAX_OFFSET


@pytest.mark.parametrize(
    "text, expected",
    [
        ("20210115", JAN15),  # midnight
        ("20210115T1234", JAN15 + 45240),  # 12*3600 + 34*60 = 45240
        ("20210115T123456", JAN15 + 45296),  # 12*3600 + 34*60 + 56 = 45296
    ],
)
def test_date_formats_as_start(text, expected):
    result = TimeRange.parse_timerange(text + "-")
    assert result.starttype is not None
    assert result.stoptype is None
    assert_near_utc(result.startts, expected)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("20210120", JAN20),  # midnight
        ("20210120T1234", JAN20 + 45240),  # 12*3600 + 34*60 = 45240
        ("20210120T123456", JAN20 + 45296),  # 45240 + 56 = 45296
    ],
)
def test_date_formats_as_stop(text, expected):
    result = TimeRange.parse_timerange("-" + text)
    assert result.starttype is None
    assert result.stoptype is not None
    assert_near_utc(result.stopts, expected)


def test_epoch_seconds_both_sides():
    result = TimeRange.parse_timerange("1610668800-1611100800")
    assert result.starttype is not None
    assert result.stoptype is not None
    assert result.startts == 1610668800  # already in seconds
    assert result.stopts == 1611100800  # already in seconds


def test_epoch_milliseconds_both_sides():
    result = TimeRange.parse_timerange("1610668800000-1611100800000")
    assert result.starttype is not None
    assert result.stoptype is not None
    assert result.startts == 1610668800  # 1610668800000 / 1000
    assert result.stopts == 1611100800  # 1611100800000 / 1000


@pytest.mark.parametrize("text", ["1610668800-", "1610668800000-"])
def test_epoch_start_only(text):
    result = TimeRange.parse_timerange(text)
    assert result.starttype is not None
    assert result.stoptype is None
    assert result.startts == 1610668800  # seconds, or milliseconds / 1000


@pytest.mark.parametrize("text", ["-1611100800", "-1611100800000"])
def test_epoch_stop_only(text):
    result = TimeRange.parse_timerange(text)
    assert result.starttype is None
    assert result.stoptype is not None
    assert result.stopts == 1611100800  # seconds, or milliseconds / 1000


def test_date_pair():
    result = TimeRange.parse_timerange("20210115-20210120")
    assert result.starttype is not None
    assert result.stoptype is not None
    assert_near_utc(result.startts, JAN15)
    assert_near_utc(result.stopts, JAN20)
    assert result.stopts - result.startts == 432000  # 5 * 86400


def test_time_of_day_difference():
    result = TimeRange.parse_timerange("20210115T1234-20210115T123456")
    assert result.stopts - result.startts == 56  # 12:34:56 - 12:34:00


def test_sides_parsed_independently_date_and_epoch():
    result = TimeRange.parse_timerange("20210115-1611100800000")
    assert_near_utc(result.startts, JAN15)
    assert result.stopts == 1611100800  # 1611100800000 / 1000


def test_sides_parsed_independently_epoch_and_datetime():
    result = TimeRange.parse_timerange("1610668800-20210120T1234")
    assert result.startts == 1610668800  # already in seconds
    assert_near_utc(result.stopts, JAN20 + 45240)  # 12*3600 + 34*60 = 45240


def test_none_gives_unbounded_range():
    result = TimeRange.parse_timerange(None)
    assert result.starttype is None
    assert result.stoptype is None


# NOT SETTLED: time zone of the date formats; are yyyymmdd and yyyymmddThhmm[ss] read as UTC or as local time?
# NOT SETTLED: epoch milliseconds that are not whole seconds; should the remainder be truncated, rounded or kept?
