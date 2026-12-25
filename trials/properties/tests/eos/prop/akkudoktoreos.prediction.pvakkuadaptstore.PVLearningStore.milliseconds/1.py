import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.pvakkuadaptstore import PVLearningStore

# Reference point: the Unix epoch, 1970-01-01T00:00:00Z.
# 2024-01-01 is day 19723 after the epoch: 19723 * 86400 = 1704067200 s.
JAN_2024_MS = 1_704_067_200_000


def ms(text, tz=None):
    stamp = pd.Timestamp(text)
    if tz is not None:
        stamp = stamp.tz_convert(tz)
    return PVLearningStore.milliseconds(stamp)


def test_epoch_is_zero():
    # 0 s * 1000 = 0
    assert ms("1970-01-01T00:00:00Z") == 0


def test_one_second_after_epoch():
    # 1 s * 1000 = 1000
    assert ms("1970-01-01T00:00:01Z") == 1000


def test_known_utc_date():
    # 18262 days * 86400 s * 1000 = 1577836800000
    assert ms("2020-01-01T00:00:00Z") == 1_577_836_800_000


def test_returns_integer():
    result = ms("2024-01-01T00:00:00Z")
    assert isinstance(result, (int, np.integer))


def test_millisecond_part_is_kept():
    # 1704067200000 + 123 = 1704067200123
    assert ms("2024-01-01T00:00:00.123Z") == JAN_2024_MS + 123


def test_before_epoch_is_negative():
    # -1 s * 1000 = -1000
    assert ms("1969-12-31T23:59:59Z") == -1000


def test_winter_offset_is_applied():
    # 01:00+01:00 is 00:00Z, so 1704067200000
    stamp = pd.Timestamp("2024-01-01 01:00:00", tz="Europe/Berlin")
    assert PVLearningStore.milliseconds(stamp) == JAN_2024_MS


def test_summer_offset_is_applied():
    # 2024-07-01 is day 19723 + 182 = 19905; 19905 * 86400 * 1000 = 1719792000000
    # 02:00+02:00 is 00:00Z
    stamp = pd.Timestamp("2024-07-01 02:00:00", tz="Europe/Berlin")
    assert PVLearningStore.milliseconds(stamp) == 1_719_792_000_000


def test_negative_utc_offset_is_applied():
    # 2023-12-31 19:00-05:00 is 2024-01-01 00:00Z
    assert ms("2023-12-31T19:00:00-05:00") == JAN_2024_MS


def test_fractional_hour_offset_is_applied():
    # 05:30+05:30 is 00:00Z
    assert ms("2024-01-01T05:30:00+05:30") == JAN_2024_MS


@pytest.mark.parametrize("zone", ["UTC", "Europe/Berlin", "America/New_York", "Asia/Kolkata"])
def test_same_instant_in_any_zone(zone):
    # Changing the zone does not change the instant: 1704067200000
    assert ms("2024-01-01T00:00:00Z", tz=zone) == JAN_2024_MS


def test_repeated_dst_hour_is_distinguished():
    # 2024-10-27 is day 20023; 20023 * 86400 = 1729987200 s
    # 02:30+02:00 = 00:30Z -> (1729987200 + 1800) * 1000 = 1729989000000
    # 02:30+01:00 = 01:30Z -> (1729987200 + 5400) * 1000 = 1729992600000
    first = ms("2024-10-27T00:30:00Z", tz="Europe/Berlin")
    second = ms("2024-10-27T01:30:00Z", tz="Europe/Berlin")
    assert first == 1_729_989_000_000
    assert second == 1_729_992_600_000


def test_spring_forward_gap_is_one_real_minute():
    # 01:59+01:00 to 03:00+02:00 is 00:59Z to 01:00Z = 60 s = 60000 ms
    before = pd.Timestamp("2024-03-31T00:59:00Z").tz_convert("Europe/Berlin")
    after = pd.Timestamp("2024-03-31T01:00:00Z").tz_convert("Europe/Berlin")
    assert PVLearningStore.milliseconds(after) - PVLearningStore.milliseconds(before) == 60_000


def test_one_day_difference():
    # 24 * 3600 * 1000 = 86400000
    assert ms("2024-01-02T00:00:00Z") - ms("2024-01-01T00:00:00Z") == 86_400_000


# NOT SETTLED: sub-millisecond precision is not addressed; should microseconds or nanoseconds be truncated, floored or rounded to the nearest millisecond?
