import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.pvakkuadaptstore import PVLearningStore

ms = PVLearningStore.milliseconds

# Reference point: the Unix epoch, 1970-01-01T00:00:00 UTC, the standard for
# timestamps in Python and pandas.
# 2024-01-01T00:00Z = 1_704_067_200 s after the epoch.
NEW_YEAR_2024_MS = 1_704_067_200_000


@pytest.mark.parametrize(
    "text, expected",
    [
        # The reference point itself.
        ("1970-01-01T00:00:00Z", 0),
        # 1 s = 1000 ms
        ("1970-01-01T00:00:01Z", 1_000),
        # 86_400 s * 1000
        ("1970-01-02T00:00:00Z", 86_400_000),
        # 1 s before the epoch
        ("1969-12-31T23:59:59Z", -1_000),
        # 946_684_800 s * 1000
        ("2000-01-01T00:00:00Z", 946_684_800_000),
        # 1_704_067_200 s * 1000
        ("2024-01-01T00:00:00Z", NEW_YEAR_2024_MS),
        # New year + 123 ms
        ("2024-01-01T00:00:00.123Z", NEW_YEAR_2024_MS + 123),
    ],
)
def test_known_utc_instants(text, expected):
    assert ms(pd.Timestamp(text)) == expected


def test_result_is_python_int():
    # The signature declares an int return value.
    assert isinstance(ms(pd.Timestamp("2024-01-01T00:00:00Z")), int)


@pytest.mark.parametrize(
    "text",
    [
        # Each of these is the instant 2024-01-01T00:00Z written with its offset.
        "2024-01-01T01:00:00+01:00",
        "2023-12-31T19:00:00-05:00",
        "2024-01-01T05:45:00+05:45",
        "2024-01-01T14:00:00+14:00",
    ],
)
def test_fixed_offsets_denote_the_same_instant(text):
    # Offset is subtracted to reach UTC, so all give 1_704_067_200 s * 1000.
    assert ms(pd.Timestamp(text)) == NEW_YEAR_2024_MS


@pytest.mark.parametrize(
    "zone", ["UTC", "Europe/Berlin", "America/New_York", "Asia/Kathmandu"]
)
def test_named_zone_conversion_does_not_change_result(zone):
    # A zone conversion changes the wall clock, not the instant.
    stamp = pd.Timestamp("2024-01-01T00:00:00Z").tz_convert(zone)
    assert ms(stamp) == NEW_YEAR_2024_MS


def test_summer_time_offset_is_applied():
    # 2024-07-01 is 31+29+31+30+31+30 = 182 days after new year.
    # 1_704_067_200 + 182*86_400 = 1_719_792_000 s (02:00 Berlin = 00:00 UTC).
    stamp = pd.Timestamp("2024-07-01 02:00:00", tz="Europe/Berlin")
    assert ms(stamp) == 1_719_792_000_000


def test_repeated_autumn_hour_is_distinguished():
    # 2024-10-27T00:00Z = 1_729_987_200 s.
    first = pd.Timestamp("2024-10-27T02:30:00+02:00").tz_convert("Europe/Berlin")
    second = pd.Timestamp("2024-10-27T02:30:00+01:00").tz_convert("Europe/Berlin")
    # 00:30 UTC: 1_729_987_200 + 1800 = 1_729_989_000 s
    assert ms(first) == 1_729_989_000_000
    # 01:30 UTC: 1_729_987_200 + 5400 = 1_729_992_600 s
    assert ms(second) == 1_729_992_600_000


def test_spring_gap_has_no_elapsed_hour():
    before = pd.Timestamp("2024-03-31 01:59:59", tz="Europe/Berlin")
    after = pd.Timestamp("2024-03-31 03:00:00", tz="Europe/Berlin")
    # 00:59:59 UTC to 01:00:00 UTC = 1 s = 1000 ms
    assert ms(after) - ms(before) == 1_000


def test_differences_equal_elapsed_milliseconds():
    start = pd.Timestamp("2024-02-28T12:00:00Z")
    offsets = np.array([1, 999, 1_000, 60_000, 3_600_000, 86_400_000])
    for offset in offsets:
        later = start + pd.Timedelta(milliseconds=int(offset))
        # elapsed time is exactly `offset` ms
        assert ms(later) - ms(start) == int(offset)


def test_sub_millisecond_part_stays_within_neighbouring_milliseconds():
    # Holds for truncation and rounding alike: the value 0.6 ms past a whole
    # millisecond must map to one of the two whole milliseconds around it.
    stamp = pd.Timestamp("2024-01-01T00:00:00.000600Z")
    assert ms(stamp) in (NEW_YEAR_2024_MS, NEW_YEAR_2024_MS + 1)


# NOT SETTLED: sub-millisecond precision is not addressed; should a timestamp with microseconds be truncated, floored or rounded to the nearest millisecond?
