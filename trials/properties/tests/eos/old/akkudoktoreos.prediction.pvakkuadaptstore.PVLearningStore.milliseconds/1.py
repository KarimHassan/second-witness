import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.pvakkuadaptstore import PVLearningStore

# 2024-01-01T00:00:00Z: 19723 days * 86400 s * 1000 = 1_704_067_200_000 ms
NEW_YEAR_2024_MS = 1_704_067_200_000


@pytest.mark.parametrize(
    "text, expected",
    [
        # The Unix epoch itself: 0 ms
        ("1970-01-01T00:00:00+00:00", 0),
        # 1 s * 1000 + 234 ms = 1234
        ("1970-01-01T00:00:01.234+00:00", 1_234),
        # 1 s before the epoch: -1 * 1000 = -1000
        ("1969-12-31T23:59:59+00:00", -1_000),
        # 10957 days * 86400 = 946_684_800 s, * 1000
        ("2000-01-01T00:00:00+00:00", 946_684_800_000),
        # See NEW_YEAR_2024_MS
        ("2024-01-01T00:00:00+00:00", NEW_YEAR_2024_MS),
    ],
)
def test_utc_timestamps(text, expected):
    assert PVLearningStore.milliseconds(pd.Timestamp(text)) == expected


@pytest.mark.parametrize(
    "text",
    [
        # Each of these is 2024-01-01T00:00:00Z, so each gives 1_704_067_200_000
        "2024-01-01T01:00:00+01:00",
        "2023-12-31T19:00:00-05:00",
        "2024-01-01T05:45:00+05:45",
    ],
)
def test_fixed_offsets_denote_the_same_instant(text):
    assert PVLearningStore.milliseconds(pd.Timestamp(text)) == NEW_YEAR_2024_MS


def test_named_zone_in_summer_time():
    # 12:00 Berlin (UTC+2) = 10:00 UTC on 2024-07-01
    # (19723 + 182) days * 86400 + 36_000 = 1_719_828_000 s
    timestamp = pd.Timestamp("2024-07-01 12:00:00", tz="Europe/Berlin")
    assert PVLearningStore.milliseconds(timestamp) == 1_719_828_000_000


def test_repeated_autumn_hour_is_distinguished():
    # 2024-10-27T00:00Z = (19723 + 300) days * 86400 = 1_729_987_200 s
    first = pd.Timestamp("2024-10-27T00:30:00Z").tz_convert("Europe/Berlin")
    second = pd.Timestamp("2024-10-27T01:30:00Z").tz_convert("Europe/Berlin")
    # Both show 02:30 on the local clock
    assert first.hour == second.hour == 2
    # (1_729_987_200 + 1800) * 1000
    assert PVLearningStore.milliseconds(first) == 1_729_989_000_000
    # (1_729_987_200 + 5400) * 1000
    assert PVLearningStore.milliseconds(second) == 1_729_992_600_000


def test_spring_forward_gap_adds_no_elapsed_time():
    # 2024-03-31T00:00Z = (19723 + 90) days * 86400 = 1_711_843_200 s
    before = pd.Timestamp("2024-03-31 01:59:59.999", tz="Europe/Berlin")
    after = pd.Timestamp("2024-03-31 03:00:00", tz="Europe/Berlin")
    # 01:00 UTC = (1_711_843_200 + 3600) * 1000
    assert PVLearningStore.milliseconds(after) == 1_711_846_800_000
    # 1 ms earlier: 1_711_846_800_000 - 1
    assert PVLearningStore.milliseconds(before) == 1_711_846_799_999


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_result_does_not_depend_on_timestamp_resolution(unit):
    timestamp = pd.Timestamp("2024-01-01T00:00:00Z").as_unit(unit)
    # Same instant in every resolution: 1_704_067_200 s * 1000
    assert PVLearningStore.milliseconds(timestamp) == NEW_YEAR_2024_MS


def test_returns_integer():
    result = PVLearningStore.milliseconds(pd.Timestamp("2024-01-01T00:00:00.005Z"))
    assert isinstance(result, (int, np.integer))
    # 1_704_067_200_000 + 5
    assert result == 1_704_067_200_005


def test_quarter_hour_series_has_constant_step():
    series = pd.date_range("2024-01-01T00:00:00Z", periods=5, freq="15min")
    values = [PVLearningStore.milliseconds(timestamp) for timestamp in series]
    # 15 min * 60 s * 1000 = 900_000 ms per step
    np.testing.assert_array_equal(np.diff(values), [900_000] * 4)


# NOT SETTLED: sub-millisecond parts of a timestamp have no stated treatment; should they be truncated, floored or rounded to the nearest millisecond?
