import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.pvakkuadaptstore import PVLearningStore

# 2024-01-01T00:00:00Z is 1_704_067_200 seconds after the Unix epoch.
JAN_2024_MS = 1_704_067_200_000


def test_unix_epoch_is_zero():
    # 0 s * 1000 = 0 ms
    assert PVLearningStore.milliseconds(pd.Timestamp("1970-01-01T00:00:00Z")) == 0


def test_one_second_after_epoch_is_one_thousand():
    # 1 s * 1000 = 1000 ms
    assert PVLearningStore.milliseconds(pd.Timestamp("1970-01-01T00:00:01Z")) == 1000


def test_known_utc_timestamp():
    # 1_704_067_200 s * 1000 = 1_704_067_200_000 ms
    result = PVLearningStore.milliseconds(pd.Timestamp("2024-01-01T00:00:00Z"))
    assert result == JAN_2024_MS


def test_result_is_int():
    result = PVLearningStore.milliseconds(pd.Timestamp("2024-01-01T00:00:00Z"))
    assert isinstance(result, (int, np.integer))


def test_whole_milliseconds_are_kept():
    # 1_704_067_200_000 ms + 123 ms = 1_704_067_200_123 ms
    result = PVLearningStore.milliseconds(pd.Timestamp("2024-01-01T00:00:00.123Z"))
    assert result == 1_704_067_200_123


def test_before_epoch_is_negative():
    # -1 s * 1000 = -1000 ms
    result = PVLearningStore.milliseconds(pd.Timestamp("1969-12-31T23:59:59Z"))
    assert result == -1000


@pytest.mark.parametrize(
    "text, zone",
    [
        # UTC+1 in winter
        ("2024-01-01 01:00:00", "Europe/Berlin"),
        # UTC+5:30
        ("2024-01-01 05:30:00", "Asia/Kolkata"),
        # UTC-5 in winter, still the previous local day
        ("2023-12-31 19:00:00", "America/New_York"),
        ("2024-01-01 00:00:00", "UTC"),
    ],
)
def test_same_instant_in_different_zones(text, zone):
    # All four local times are 2024-01-01T00:00:00Z = 1_704_067_200_000 ms
    result = PVLearningStore.milliseconds(pd.Timestamp(text, tz=zone))
    assert result == JAN_2024_MS


def test_fixed_offset_timestamp():
    # 02:00+02:00 = 00:00Z, so 1_704_067_200_000 ms
    result = PVLearningStore.milliseconds(pd.Timestamp("2024-01-01T02:00:00+02:00"))
    assert result == JAN_2024_MS


def test_summer_time_offset_is_applied():
    # Jan..Jun 2024 = 31+29+31+30+31+30 = 182 days
    # (1_704_067_200 + 182 * 86_400) s = 1_719_792_000 s
    # 02:00 in Berlin summer time (UTC+2) is 00:00Z
    timestamp = pd.Timestamp("2024-07-01 02:00:00", tz="Europe/Berlin")
    assert PVLearningStore.milliseconds(timestamp) == 1_719_792_000_000


def test_repeated_autumn_hour_gives_distinct_instants():
    # 2024-10-27T00:00Z = 1_719_792_000 + (31+31+30+26) * 86_400 = 1_729_987_200 s
    # 02:30+02:00 = 00:30Z -> 1_729_987_200 + 1800 = 1_729_989_000 s
    # 02:30+01:00 = 01:30Z -> 1_729_987_200 + 5400 = 1_729_992_600 s
    first = pd.Timestamp("2024-10-27T00:30:00Z").tz_convert("Europe/Berlin")
    second = pd.Timestamp("2024-10-27T01:30:00Z").tz_convert("Europe/Berlin")
    assert PVLearningStore.milliseconds(first) == 1_729_989_000_000
    assert PVLearningStore.milliseconds(second) == 1_729_992_600_000


def test_spring_forward_is_one_real_second():
    # 2024-03-31T00:00Z = 1_704_067_200 + (31+29+30) * 86_400 = 1_711_843_200 s
    # 01:59:59+01:00 = 00:59:59Z -> 1_711_846_799 s
    # 03:00:00+02:00 = 01:00:00Z -> 1_711_846_800 s
    before = pd.Timestamp("2024-03-31 01:59:59", tz="Europe/Berlin")
    after = pd.Timestamp("2024-03-31 03:00:00", tz="Europe/Berlin")
    assert PVLearningStore.milliseconds(before) == 1_711_846_799_000
    assert PVLearningStore.milliseconds(after) == 1_711_846_800_000


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timestamp_resolution_does_not_change_result(unit):
    # The same instant at any storage resolution is 1_704_067_200_000 ms
    timestamp = pd.Timestamp("2024-01-01T00:00:00Z").as_unit(unit)
    assert PVLearningStore.milliseconds(timestamp) == JAN_2024_MS

# NOT SETTLED: sub-millisecond precision; should a timestamp with microseconds or nanoseconds be truncated, floored or rounded to the nearest millisecond (which also matters before 1970)?
