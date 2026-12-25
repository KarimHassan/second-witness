import pytest

from freqtrade.configuration.timerange import TimeRange

DAY = 86400  # 24 * 3600


def midnight(day):
    # Take the timestamp from the library's parser, so no time zone is assumed here.
    return TimeRange.parse_timerange(f"{day}-").startts


@pytest.mark.parametrize(
    "text",
    [
        "20230101-20230131",  # both parts, both at midnight
        "20240229-20240301",  # leap day
        "20231231-20240101",  # year boundary
        "20230101-",  # stop not set, so it is left out
        "-20230131",  # start not set, so it is left out
        "20230101T1230-20230131T1845",  # neither side at midnight, no seconds
        "20230101T123015-20230131T184550",  # neither side at midnight, with seconds
        "20230101T1230-",
        "-20230131T1845",
        "20230101T000001-",  # one second after midnight is not aligned
        "-20230131T235959",  # one second before midnight is not aligned
    ],
)
def test_round_trip_with_parse_timerange(text):
    # The documented format is the one parse_timerange uses, so the text is unchanged.
    assert TimeRange.parse_timerange(text).timerange_str == text


def test_constructed_both_dates_at_midnight():
    start = midnight("20230101")
    stop = start + 30 * DAY  # 1 Jan + 30 days = 31 Jan
    timerange = TimeRange("date", "date", start, stop)
    assert timerange.timerange_str == "20230101-20230131"


def test_constructed_start_only():
    timerange = TimeRange("date", None, midnight("20230315"), 0)
    assert timerange.timerange_str == "20230315-"  # stop left out


def test_constructed_stop_only():
    timerange = TimeRange(None, "date", 0, midnight("20230315"))
    assert timerange.timerange_str == "-20230315"  # start left out


def test_stop_value_ignored_when_stoptype_is_none():
    start = midnight("20230101")
    timerange = TimeRange("date", None, start, start + 5 * DAY)
    assert timerange.timerange_str == "20230101-"  # stopts is not used


def test_start_value_ignored_when_starttype_is_none():
    start = midnight("20230101")
    timerange = TimeRange(None, "date", start, start + 5 * DAY)  # 1 Jan + 5 = 6 Jan
    assert timerange.timerange_str == "-20230106"  # startts is not used


def test_constructed_not_aligned_without_seconds():
    base = midnight("20230101")
    start = base + 9 * 3600 + 5 * 60  # 32400 + 300 = 32700 s, 09:05
    stop = base + DAY + 23 * 3600 + 59 * 60  # 2 Jan, 23:59
    timerange = TimeRange("date", "date", start, stop)
    assert timerange.timerange_str == "20230101T0905-20230102T2359"


def test_constructed_not_aligned_with_seconds():
    base = midnight("20230101")
    start = base + 1 * 3600 + 2 * 60 + 3  # 3600 + 120 + 3 = 3723 s, 01:02:03
    stop = base + DAY + 4 * 3600 + 5 * 60 + 6  # 2 Jan, 04:05:06
    timerange = TimeRange("date", "date", start, stop)
    assert timerange.timerange_str == "20230101T010203-20230102T040506"


def test_string_follows_subtract_start():
    timerange = TimeRange.parse_timerange("20230102-20230110")
    timerange.subtract_start(3600)  # 2 Jan 00:00 - 1 h = 1 Jan 23:00
    timerange_start_only = TimeRange("date", None, timerange.startts, 0)
    assert timerange_start_only.timerange_str == "20230101T2300-"


def test_string_follows_subtract_start_by_whole_day():
    timerange = TimeRange.parse_timerange("20230102-20230110")
    timerange.subtract_start(DAY)  # 2 Jan - 1 day = 1 Jan, still midnight
    assert timerange.timerange_str == "20230101-20230110"


# NOT SETTLED: when only one side is off midnight (or only one side has seconds), does the other side keep the shorter format or switch to the longer one too?
# NOT SETTLED: the time zone that defines the dates and "midnight" is not stated; is it always UTC?
