import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.request.grid import TimeGrid


def make_grid(interval_seconds, start=None, observation=None, control_slots=None):
    """Build a self-consistent grid for the given slot duration."""
    if start is None:
        start = pendulum.datetime(2025, 6, 15, 10, 0, tz="Europe/Berlin")
    if observation is None:
        observation = start
    origin = start.start_of("day")
    slots_per_hour = 3600 // interval_seconds
    # Elapsed seconds since local midnight divided by the slot duration
    first = int((start.timestamp() - origin.timestamp()) // interval_seconds)
    if control_slots is None:
        control_slots = 24 * slots_per_hour
    return TimeGrid(
        interval_seconds=interval_seconds,
        start=start,
        observation=observation,
        origin=origin,
        first=first,
        control_slots=control_slots,
        requested_tail_slots=12 * slots_per_hour,
        prediction_hours=48,
        configured_tail_slots=12 * slots_per_hour,
    )


def test_slot_duration_of_hourly_grid_is_one_hour():
    grid = make_grid(3600)
    # 3600 s / 3600 s/h = 1.0 h
    assert grid.slot_duration_h == pytest.approx(1.0)


def test_slot_duration_of_quarter_hour_grid_is_a_quarter_hour():
    grid = make_grid(900)
    # 900 s / 3600 s/h = 0.25 h
    assert grid.slot_duration_h == pytest.approx(0.25)


@pytest.mark.parametrize(
    "interval_seconds, expected_h",
    [
        (900, 0.25),  # 900 / 3600 = 0.25
        (3600, 1.0),  # 3600 / 3600 = 1.0
    ],
)
def test_slot_duration_does_not_depend_on_the_moment_within_slot_zero(
    interval_seconds, expected_h
):
    start = pendulum.datetime(2025, 6, 15, 10, 0, tz="Europe/Berlin")
    # The run is 7 minutes into slot 0; the slot itself keeps its full duration
    grid = make_grid(interval_seconds, start=start, observation=start.add(minutes=7))
    assert grid.slot_duration_h == pytest.approx(expected_h)


@pytest.mark.parametrize(
    "month, day",
    [
        (3, 30),  # spring forward in Europe/Berlin, 23 h day
        (10, 26),  # fall back in Europe/Berlin, 25 h day
    ],
)
@pytest.mark.parametrize(
    "interval_seconds, expected_h",
    [
        (900, 0.25),  # 900 / 3600 = 0.25
        (3600, 1.0),  # 3600 / 3600 = 1.0
    ],
)
def test_slot_duration_is_unchanged_on_daylight_saving_days(
    month, day, interval_seconds, expected_h
):
    start = pendulum.datetime(2025, month, day, 12, 0, tz="Europe/Berlin")
    grid = make_grid(interval_seconds, start=start)
    assert grid.slot_duration_h == pytest.approx(expected_h)


@pytest.mark.parametrize("control_slots", [1, 24, 192])
def test_slot_duration_does_not_depend_on_the_horizon_length(control_slots):
    grid = make_grid(900, control_slots=control_slots)
    # 900 / 3600 = 0.25
    assert grid.slot_duration_h == pytest.approx(0.25)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_times_slots_per_hour_is_one_hour(interval_seconds):
    grid = make_grid(interval_seconds)
    # 0.25 h * 4 = 1 h and 1.0 h * 1 = 1 h
    assert grid.slot_duration_h * grid.slots_per_hour == pytest.approx(1.0)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_matches_spacing_of_slot_starts(interval_seconds):
    grid = make_grid(interval_seconds)
    spacing_s = grid.slot_start(1).timestamp() - grid.slot_start(0).timestamp()
    # spacing [s] / 3600 = slot duration [h]
    assert grid.slot_duration_h == pytest.approx(spacing_s / 3600)


def test_slot_duration_converts_power_to_energy_per_slot():
    grid = make_grid(900)
    power_w = np.array([0.0, 1000.0, 4000.0])
    # energy [Wh] = power [W] * 0.25 h = [0, 250, 1000]
    np.testing.assert_allclose(power_w * grid.slot_duration_h, [0.0, 250.0, 1000.0])
