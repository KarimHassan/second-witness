import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.request.grid import TimeGrid


def make_grid(interval_seconds, minute=0, observation_offset_s=0):
    slots_per_hour = 3600 // interval_seconds  # 3600/3600 = 1, 3600/900 = 4
    origin = pendulum.datetime(2025, 6, 15, 0, 0, tz="UTC")
    start = pendulum.datetime(2025, 6, 15, 10, minute, tz="UTC")
    return TimeGrid(
        interval_seconds=interval_seconds,
        start=start,
        observation=start.add(seconds=observation_offset_s),
        origin=origin,
        first=10 * slots_per_hour + minute * 60 // interval_seconds,
        control_slots=24 * slots_per_hour,
        requested_tail_slots=0,
        prediction_hours=48,
        configured_tail_slots=0,
    )


@pytest.mark.parametrize(
    "interval_seconds, expected_h",
    [
        (3600, 1.0),  # 3600 s / 3600 s/h = 1.0 h
        (900, 0.25),  # 900 s / 3600 s/h = 0.25 h
    ],
)
def test_slot_duration_h_converts_seconds_to_hours(interval_seconds, expected_h):
    assert make_grid(interval_seconds).slot_duration_h == pytest.approx(expected_h)


@pytest.mark.parametrize(
    "interval_seconds, minute, observation_offset_s, expected_h",
    [
        (900, 15, 0, 0.25),  # 900 / 3600 = 0.25, start at 10:15
        (900, 45, 450, 0.25),  # 900 / 3600 = 0.25, run halfway through slot 0
        (3600, 0, 1800, 1.0),  # 3600 / 3600 = 1.0, run halfway through slot 0
    ],
)
def test_slot_duration_h_is_full_slot_regardless_of_run_time(
    interval_seconds, minute, observation_offset_s, expected_h
):
    grid = make_grid(interval_seconds, minute, observation_offset_s)
    assert grid.slot_duration_h == pytest.approx(expected_h)


@pytest.mark.parametrize(
    "interval_seconds, expected_total_h",
    [
        (3600, 24.0),  # 24 slots * 1.0 h = 24 h
        (900, 24.0),  # 96 slots * 0.25 h = 24 h
    ],
)
def test_slot_duration_h_sums_to_control_horizon(interval_seconds, expected_total_h):
    grid = make_grid(interval_seconds)
    durations = np.full(grid.control_slots, grid.slot_duration_h)
    assert durations.sum() == pytest.approx(expected_total_h)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_h_times_slots_per_hour_is_one_hour(interval_seconds):
    grid = make_grid(interval_seconds)
    # 0.25 h * 4 = 1 h; 1.0 h * 1 = 1 h
    assert grid.slot_duration_h * grid.slots_per_hour == pytest.approx(1.0)


@pytest.mark.parametrize(
    "interval_seconds, expected_h",
    [
        (900, 0.25),  # 900 s / 3600 = 0.25 h
        (3600, 1.0),  # 3600 s / 3600 = 1.0 h
    ],
)
def test_slot_duration_h_matches_spacing_of_slot_starts(interval_seconds, expected_h):
    grid = make_grid(interval_seconds)
    spacing_s = (grid.slot_start(1) - grid.slot_start(0)).total_seconds()
    assert spacing_s / 3600 == pytest.approx(expected_h)
    assert grid.slot_duration_h == pytest.approx(expected_h)
