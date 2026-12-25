import pytest

from freqtrade.configuration.timerange import TimeRange


@pytest.mark.parametrize(
    "startts, seconds, expected",
    [
        (1_000_000, 300, 999_700),  # 1000000 - 300 = 999700
        (1_600_000_000, 3600, 1_599_996_400),  # 1600000000 - 3600 = 1599996400
        (1_600_000_000, 86400, 1_599_913_600),  # 1600000000 - 86400 = 1599913600
        (1_600_000_000, 1, 1_599_999_999),  # 1600000000 - 1 = 1599999999
        (1_600_000_000, 0, 1_600_000_000),  # 1600000000 - 0 = 1600000000
    ],
)
def test_subtract_start_subtracts_seconds_from_startts(startts, seconds, expected):
    timerange = TimeRange("date", None, startts, 0)
    timerange.subtract_start(seconds)
    assert timerange.startts == expected


def test_subtract_start_returns_none():
    timerange = TimeRange("date", None, 1_600_000_000, 0)
    assert timerange.subtract_start(60) is None


def test_subtract_start_accumulates_over_repeated_calls():
    timerange = TimeRange("date", None, 1_600_000_000, 0)
    timerange.subtract_start(60)
    timerange.subtract_start(240)
    assert timerange.startts == 1_599_999_700  # 1600000000 - 60 - 240 = 1599999700


def test_subtract_start_leaves_stop_and_types_unchanged():
    timerange = TimeRange("date", "date", 1_600_000_000, 1_700_000_000)
    timerange.subtract_start(3600)
    assert timerange.startts == 1_599_996_400  # 1600000000 - 3600 = 1599996400
    assert timerange.stopts == 1_700_000_000  # stop is not mentioned, so unchanged
    assert timerange.starttype == "date"
    assert timerange.stoptype == "date"


def test_subtract_start_does_nothing_to_unset_start():
    timerange = TimeRange()
    timerange.subtract_start(3600)
    assert timerange.startts == 0  # startts not set, so no subtraction


def test_subtract_start_with_only_stop_set():
    timerange = TimeRange(None, "date", 0, 1_700_000_000)
    timerange.subtract_start(3600)
    assert timerange.startts == 0  # startts not set, so no subtraction
    assert timerange.stopts == 1_700_000_000  # unchanged


def test_subtract_start_does_not_affect_earlier_copy():
    original = TimeRange("date", None, 1_600_000_000, 0)
    duplicate = original.copy()
    original.subtract_start(100)
    assert original.startts == 1_599_999_900  # 1600000000 - 100 = 1599999900
    assert duplicate.startts == 1_600_000_000  # copy is documented as independent


# NOT SETTLED: "if startts is set" could mean a nonzero startts or a non-None starttype (the class says a value with a None type is not used), so should a nonzero startts with starttype None be reduced?
