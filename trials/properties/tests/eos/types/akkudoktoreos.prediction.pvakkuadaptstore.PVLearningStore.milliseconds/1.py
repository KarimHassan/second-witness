import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.pvakkuadaptstore import PVLearningStore

# Milliseconds are counted from the Unix epoch, 1970-01-01T00:00:00Z.
# 2024-01-01 is day 19723 after the epoch: 19723 * 86400 = 1_704_067_200 s.
JAN_2024_MS = 1_704_067_200_000


def ms(timestamp):
    return PVLearningStore.milliseconds(timestamp)


def test_epoch_is_zero():
    # 0 s * 1000 = 0
    assert ms(pd.Timestamp("1970-01-01 00:00:00", tz="UTC")) == 0


def test_known_utc_date():
    # 19723 d * 86400 s * 1000 = 1_704_067_200_000
    assert ms(pd.Timestamp("2024-01-01 00:00:00", tz="UTC")) == JAN_2024_MS


def test_returns_integer():
    result = ms(pd.Timestamp("2024-01-01 00:00:00", tz="UTC"))
    assert isinstance(result, (int, np.integer))


def test_one_second_after_epoch():
    # 1 s * 1000 = 1000
    assert ms(pd.Timestamp("1970-01-01 00:00:01", tz="UTC")) == 1_000


def test_before_epoch_is_negative():
    # -1 s * 1000 = -1000
    assert ms(pd.Timestamp("1969-12-31 23:59:59", tz="UTC")) == -1_000


@pytest.mark.parametrize("millis", [1, 123, 500, 999])
def test_whole_milliseconds_are_preserved(millis):
    timestamp = pd.Timestamp("2024-01-01 00:00:00", tz="UTC") + pd.Timedelta(milliseconds=millis)
    # 1_704_067_200_000 + millis
    assert ms(timestamp) == JAN_2024_MS + millis


@pytest.mark.parametrize(
    "text",
    [
        "2024-01-01T01:00:00+01:00",  # 01:00 - 1 h = 00:00Z
        "2023-12-31T19:00:00-05:00",  # 19:00 + 5 h = 00:00Z next day
        "2024-01-01T05:45:00+05:45",  # 05:45 - 5 h 45 min = 00:00Z
    ],
)
def test_fixed_offsets_denote_same_instant(text):
    # all equal 2024-01-01T00:00:00Z = 1_704_067_200_000
    assert ms(pd.Timestamp(text)) == JAN_2024_MS


def test_named_zone_in_summer():
    # 02:00 Berlin (UTC+2) = 2024-07-01 00:00Z
    # day 19723 + 182 = 19905; 19905 * 86400 * 1000 = 1_719_792_000_000
    timestamp = pd.Timestamp("2024-07-01 02:00:00", tz="Europe/Berlin")
    assert ms(timestamp) == 1_719_792_000_000


def test_repeated_dst_hour_is_distinguished():
    # 2024-10-27 00:00Z is day 20023: 20023 * 86400 = 1_729_987_200 s
    first = pd.Timestamp("2024-10-27T00:30:00Z").tz_convert("Europe/Berlin")
    second = pd.Timestamp("2024-10-27T01:30:00Z").tz_convert("Europe/Berlin")
    # (1_729_987_200 + 1800) * 1000
    assert ms(first) == 1_729_989_000_000
    # (1_729_987_200 + 5400) * 1000
    assert ms(second) == 1_729_992_600_000


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_result_does_not_depend_on_timestamp_resolution(unit):
    timestamp = pd.Timestamp("2024-01-01 00:00:00", tz="UTC").as_unit(unit)
    # 1_704_067_200 s * 1000
    assert ms(timestamp) == JAN_2024_MS


# NOT SETTLED: the documentation does not say how sub-millisecond parts are handled; should a timestamp such as 00:00:00.000900 be truncated, floored or rounded to the nearest millisecond?
