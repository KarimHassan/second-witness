import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.pvakkuadaptstore import PVLearningStore

# Epoch values are counted from the Unix epoch, 1970-01-01T00:00:00Z.
# 2024-01-01 is day 19723 after the epoch: 19723 * 86400 = 1_704_067_200 s.


def ms(timestamp):
    return PVLearningStore.milliseconds(timestamp)


@pytest.mark.parametrize(
    "text, expected",
    [
        # the epoch itself: 0 s * 1000
        ("1970-01-01T00:00:00+00:00", 0),
        # 1 s * 1000
        ("1970-01-01T00:00:01+00:00", 1_000),
        # -1 s * 1000
        ("1969-12-31T23:59:59+00:00", -1_000),
        # 19723 * 86400 * 1000
        ("2024-01-01T00:00:00+00:00", 1_704_067_200_000),
        # (19723 + 59) * 86400 * 1000
        ("2024-02-29T00:00:00+00:00", 1_709_164_800_000),
        # 1_704_067_200 * 1000 + 123
        ("2024-01-01T00:00:00.123+00:00", 1_704_067_200_123),
    ],
)
def test_known_utc_instants(text, expected):
    assert ms(pd.Timestamp(text)) == expected


def test_returns_integer():
    result = ms(pd.Timestamp("2024-01-01T00:00:00.123", tz="UTC"))
    assert isinstance(result, (int, np.integer))


@pytest.mark.parametrize(
    "text",
    [
        "2024-01-01T01:00:00+01:00",  # 01:00 - 1 h = 00:00Z
        "2024-01-01T05:30:00+05:30",  # 05:30 - 5 h 30 min = 00:00Z
        "2023-12-31T19:00:00-05:00",  # 19:00 + 5 h = 00:00Z next day
    ],
)
def test_fixed_offsets_denote_the_same_instant(text):
    # 19723 * 86400 * 1000
    assert ms(pd.Timestamp(text)) == 1_704_067_200_000


def test_named_zone_in_summer():
    timestamp = pd.Timestamp("2024-07-01 12:00:00", tz="Europe/Berlin")
    # 12:00 CEST = 10:00Z; day 19723 + 182 = 19905
    # (19905 * 86400 + 36000) * 1000
    assert ms(timestamp) == 1_719_828_000_000


def test_repeated_local_hour_is_distinguished():
    first = pd.Timestamp("2024-10-27T00:30:00Z").tz_convert("Europe/Berlin")
    second = pd.Timestamp("2024-10-27T01:30:00Z").tz_convert("Europe/Berlin")
    # day 20023: (20023 * 86400 + 1800) * 1000
    assert ms(first) == 1_729_989_000_000
    # day 20023: (20023 * 86400 + 5400) * 1000
    assert ms(second) == 1_729_992_600_000


def test_spring_forward_gap_counts_elapsed_time():
    before = pd.Timestamp("2024-03-31 01:59:59", tz="Europe/Berlin")
    after = pd.Timestamp("2024-03-31 03:00:00", tz="Europe/Berlin")
    # 00:59:59Z: (19813 * 86400 + 3599) * 1000
    assert ms(before) == 1_711_846_799_000
    # 01:00:00Z: (19813 * 86400 + 3600) * 1000
    assert ms(after) == 1_711_846_800_000


# NOT SETTLED: the docstring does not say how sub-millisecond precision is handled; should microseconds and nanoseconds be truncated, floored or rounded (this also matters before 1970)?
