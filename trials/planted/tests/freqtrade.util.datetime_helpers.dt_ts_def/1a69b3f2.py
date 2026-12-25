from datetime import datetime, timedelta, timezone

import pytest

from freqtrade.util.datetime_helpers import dt_ts_def


def test_none_returns_zero_when_default_omitted():
    assert dt_ts_def(None) == 0  # documented default: int = 0


@pytest.mark.parametrize("default", [0, 1, -1, 42, 1_704_067_200_000])
def test_none_returns_given_default(default):
    assert dt_ts_def(None, default) == default  # passed through unchanged


def test_none_returns_default_passed_by_keyword():
    assert dt_ts_def(None, default=123) == 123  # given default


@pytest.mark.parametrize(
    "dt, expected",
    [
        # 0 s * 1000
        (datetime(1970, 1, 1, tzinfo=timezone.utc), 0),
        # 1 s * 1000
        (datetime(1970, 1, 1, 0, 0, 1, tzinfo=timezone.utc), 1_000),
        # 10957 days * 86400 = 946684800 s; * 1000
        (datetime(2000, 1, 1, tzinfo=timezone.utc), 946_684_800_000),
        # 19723 days * 86400 = 1704067200 s; * 1000
        (datetime(2024, 1, 1, tzinfo=timezone.utc), 1_704_067_200_000),
        # 1704067200 + (31 + 29 + 14) * 86400 + 12*3600 + 34*60 + 56
        # = 1710506096 s; * 1000
        (datetime(2024, 3, 15, 12, 34, 56, tzinfo=timezone.utc), 1_710_506_096_000),
        # -1 s * 1000
        (datetime(1969, 12, 31, 23, 59, 59, tzinfo=timezone.utc), -1_000),
    ],
)
def test_utc_datetime_returns_milliseconds(dt, expected):
    assert dt_ts_def(dt) == expected


@pytest.mark.parametrize(
    "microsecond, expected",
    [
        # 1704067200 * 1000 + 1
        (1_000, 1_704_067_200_001),
        # 1704067200 * 1000 + 123
        (123_000, 1_704_067_200_123),
        # 1704067200 * 1000 + 500
        (500_000, 1_704_067_200_500),
        # 1704067200 * 1000 + 999
        (999_000, 1_704_067_200_999),
    ],
)
def test_whole_milliseconds_are_preserved(microsecond, expected):
    dt = datetime(2024, 1, 1, microsecond=microsecond, tzinfo=timezone.utc)
    assert dt_ts_def(dt) == expected


@pytest.mark.parametrize(
    "dt",
    [
        # 02:00 at +02:00 is 00:00 UTC
        datetime(2024, 1, 1, 2, 0, tzinfo=timezone(timedelta(hours=2))),
        # 19:00 on Dec 31 at -05:00 is 00:00 UTC on Jan 1
        datetime(2023, 12, 31, 19, 0, tzinfo=timezone(timedelta(hours=-5))),
        # 05:30 at +05:30 is 00:00 UTC
        datetime(2024, 1, 1, 5, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))),
    ],
)
def test_non_utc_aware_datetime_is_converted_to_utc(dt):
    assert dt_ts_def(dt) == 1_704_067_200_000  # 1704067200 s * 1000


def test_default_is_ignored_when_datetime_given():
    dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    assert dt_ts_def(dt, default=999) == 1_704_067_200_000  # 1704067200 s * 1000


def test_epoch_datetime_does_not_fall_back_to_default():
    dt = datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert dt_ts_def(dt, default=999) == 0  # 0 s * 1000, dt is not None


def test_result_is_int():
    dt = datetime(2024, 1, 1, microsecond=500_000, tzinfo=timezone.utc)
    assert isinstance(dt_ts_def(dt), int)  # signature returns int


# NOT SETTLED: naive datetimes have no stated time zone. Should a dt without tzinfo be read as UTC or as system local time?
# NOT SETTLED: the rounding of sub-millisecond precision is unstated. Should leftover microseconds be truncated or rounded to the nearest millisecond?
