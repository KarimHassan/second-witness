from dataclasses import replace

import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.request.grid import TimeGrid


def make_grid(interval_seconds, observation_offset_seconds=0):
    origin = pendulum.datetime(2025, 6, 15, 0, 0, 0, tz="Europe/Berlin")
    start = pendulum.datetime(2025, 6, 15, 10, 0, 0, tz="Europe/Berlin")
    slots_per_hour = 3600 // interval_seconds
    return TimeGrid(
        interval_seconds=interval_seconds,
        start=start,
        observation=start.add(seconds=observation_offset_seconds),
        origin=origin,
        first=10 * slots_per_hour,  # 10 h from origin to start
        control_slots=24 * slots_per_hour,  # 24 h control horizon
        requested_tail_slots=24 * slots_per_hour,  # 24 h tail
        prediction_hours=48,
        configured_tail_slots=24 * slots_per_hour,  # 24 h tail
    )


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 s / 3600 s/h = 0.25 h
        (3600, 1.0),  # 3600 s / 3600 s/h = 1.0 h
    ],
)
def test_slot_duration_h_for_supported_intervals(interval_seconds, expected_hours):
    grid = make_grid(interval_seconds)
    assert grid.slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize(
    "interval_seconds, offset_seconds, expected_hours",
    [
        (900, 450, 0.25),  # full slot: 900 / 3600 = 0.25 h, not the remaining 450 s
        (3600, 1800, 1.0),  # full slot: 3600 / 3600 = 1.0 h, not the remaining 1800 s
    ],
)
def test_slot_duration_h_is_full_duration_when_run_is_mid_slot(
    interval_seconds, offset_seconds, expected_hours
):
    grid = make_grid(interval_seconds, offset_seconds)
    assert grid.slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize(
    "interval_seconds, slots, expected_hours",
    [
        (900, 96, 24.0),  # 96 slots * 0.25 h = 24 h
        (3600, 24, 24.0),  # 24 slots * 1.0 h = 24 h
    ],
)
def test_slot_duration_h_converts_slot_count_to_hours(interval_seconds, slots, expected_hours):
    grid = make_grid(interval_seconds)
    durations = np.full(slots, grid.slot_duration_h)
    assert np.sum(durations) == pytest.approx(expected_hours)


def test_slot_duration_h_follows_interval_of_replaced_grid():
    hourly = make_grid(3600)
    quarter = replace(hourly, interval_seconds=900)
    assert quarter.slot_duration_h == pytest.approx(0.25)  # 900 / 3600 = 0.25 h
    assert hourly.slot_duration_h == pytest.approx(1.0)  # 3600 / 3600 = 1.0 h
