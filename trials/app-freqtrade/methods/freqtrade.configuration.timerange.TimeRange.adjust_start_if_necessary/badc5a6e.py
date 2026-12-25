import pytest
from datetime import datetime, timezone

from freqtrade.configuration.timerange import TimeRange


# 2021-01-01 00:00:00 UTC
START = 1609459200
# 2021-02-01 00:00:00 UTC: 1609459200 + 31 * 86400
STOP = 1612137600


def _dt(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _range():
    return TimeRange("date", "date", START, STOP)


@pytest.mark.parametrize(
    "timeframe_secs, candles, expected",
    [
        (60, 1, 1609459260),  # 1609459200 + 1 * 60
        (300, 20, 1609465200),  # 1609459200 + 20 * 300 = +6000
        (3600, 30, 1609567200),  # 1609459200 + 30 * 3600 = +108000
        (86400, 10, 1610323200),  # 1609459200 + 10 * 86400 = +864000
    ],
)
def test_data_beginning_at_start_moves_start_forward(timeframe_secs, candles, expected):
    # Data begins exactly at the start, so no startup candles are available.
    timerange = _range()
    timerange.adjust_start_if_necessary(timeframe_secs, candles, _dt(START))
    assert timerange.startts == expected


def test_returns_none():
    timerange = _range()
    result = timerange.adjust_start_if_necessary(300, 20, _dt(START))
    assert result is None


def test_startdt_reflects_adjusted_start():
    timerange = _range()
    timerange.adjust_start_if_necessary(300, 20, _dt(START))
    # 1609459200 + 20 * 300 = 1609465200, which is 2021-01-01 01:40 UTC
    assert timerange.startdt == datetime(2021, 1, 1, 1, 40, tzinfo=timezone.utc)


def test_stop_is_not_changed_when_start_moves():
    timerange = _range()
    timerange.adjust_start_if_necessary(300, 20, _dt(START))
    assert timerange.stopts == 1612137600  # original STOP
    assert timerange.stoptype == "date"
    assert timerange.starttype == "date"


def test_data_beginning_after_start_moves_start_at_least_by_startup_candles():
    timerange = _range()
    # Data begins one day after the requested start.
    timerange.adjust_start_if_necessary(3600, 10, _dt(START + 86400))
    # Lower bound: 1609459200 + 10 * 3600 = 1609495200
    assert timerange.startts >= 1609495200
    assert timerange.stopts == 1612137600  # original STOP


@pytest.mark.parametrize(
    "seconds_before_start",
    [
        20 * 300,  # exactly the 20 requested candles available
        100 * 300,  # more than requested available
        30 * 86400,  # far more than requested available
    ],
)
def test_enough_earlier_data_leaves_range_unchanged(seconds_before_start):
    timerange = _range()
    timerange.adjust_start_if_necessary(300, 20, _dt(START - seconds_before_start))
    assert timerange.startts == 1609459200  # original START
    assert timerange.stopts == 1612137600  # original STOP


def test_some_earlier_data_leaves_start_unchanged():
    # 5 of 20 candles are available. The documentation applies the adjustment
    # only if no startup candles were available.
    timerange = _range()
    timerange.adjust_start_if_necessary(300, 20, _dt(START - 5 * 300))
    assert timerange.startts == 1609459200  # original START


def test_adjusting_a_copy_leaves_original_unchanged():
    original = _range()
    duplicate = original.copy()
    duplicate.adjust_start_if_necessary(300, 20, _dt(START))
    assert duplicate.startts == 1609465200  # 1609459200 + 20 * 300
    assert original.startts == 1609459200  # original START


# LOOKS WRONG: "Applies only if no startup-candles have been available", I would expect adjustment whenever fewer than startup_candles precede the start, because a partial warmup (e.g. 5 of 20) is still insufficient.

# NOT SETTLED: When min_date is later than startts, should the candles be added to startts or to min_date?
# NOT SETTLED: When starttype is None (open start), should the start be left unset or set to min_date plus the startup candles?
