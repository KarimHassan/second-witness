import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.request.grid import TimeGrid


def make_grid(
    interval_seconds,
    *,
    start=None,
    observation=None,
    control_slots=None,
    requested_tail_slots=0,
    prediction_hours=48,
    configured_tail_slots=0,
):
    """Build a self-consistent grid from the documented attributes."""
    if start is None:
        start = pendulum.datetime(2025, 1, 15, 10, 0, tz="UTC")
    if observation is None:
        observation = start
    origin = start.start_of("day")
    # Index of start on the grid beginning at origin: elapsed seconds / slot seconds.
    first = int((start.timestamp() - origin.timestamp()) // interval_seconds)
    if control_slots is None:
        # 24 h control horizon: 24 * 3600 / interval_seconds slots.
        control_slots = 24 * 3600 // interval_seconds
    return TimeGrid(
        interval_seconds=interval_seconds,
        start=start,
        observation=observation,
        origin=origin,
        first=first,
        control_slots=control_slots,
        requested_tail_slots=requested_tail_slots,
        prediction_hours=prediction_hours,
        configured_tail_slots=configured_tail_slots,
    )


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 s / 3600 s/h = 0.25 h
        (3600, 1.0),  # 3600 s / 3600 s/h = 1.0 h
    ],
)
def test_slot_duration_h_converts_seconds_to_hours(interval_seconds, expected_hours):
    grid = make_grid(interval_seconds)

    assert grid.slot_duration_h == pytest.approx(expected_hours)


def test_slot_duration_h_quarter_hour_is_not_truncated_to_zero():
    grid = make_grid(900)

    # 900 / 3600 = 0.25; integer division would give 0
    assert grid.slot_duration_h > 0
    assert grid.slot_duration_h == pytest.approx(0.25)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_h_is_a_real_number_property(interval_seconds):
    grid = make_grid(interval_seconds)

    value = grid.slot_duration_h

    assert not callable(value)
    assert np.isscalar(value)
    assert np.isfinite(value)


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 / 3600 = 0.25 h
        (3600, 1.0),  # 3600 / 3600 = 1.0 h
    ],
)
def test_slot_duration_h_unaffected_by_partial_first_slot(interval_seconds, expected_hours):
    start = pendulum.datetime(2025, 1, 15, 10, 0, tz="UTC")
    # The run happens 5 minutes into slot 0; the slot duration stays the full slot.
    grid = make_grid(interval_seconds, start=start, observation=start.add(minutes=5))

    assert grid.slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 / 3600 = 0.25 h
        (3600, 1.0),  # 3600 / 3600 = 1.0 h
    ],
)
def test_slot_duration_h_independent_of_horizon_settings(interval_seconds, expected_hours):
    grid = make_grid(
        interval_seconds,
        control_slots=7,
        requested_tail_slots=13,
        prediction_hours=72,
        configured_tail_slots=29,
    )

    assert grid.slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize(
    "start",
    [
        # Day of the spring clock change in Europe/Berlin
        pendulum.datetime(2025, 3, 30, 12, 0, tz="Europe/Berlin"),
        # Day of the autumn clock change in Europe/Berlin
        pendulum.datetime(2025, 10, 26, 12, 0, tz="Europe/Berlin"),
    ],
)
@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 / 3600 = 0.25 h
        (3600, 1.0),  # 3600 / 3600 = 1.0 h
    ],
)
def test_slot_duration_h_unaffected_by_clock_change_days(start, interval_seconds, expected_hours):
    grid = make_grid(interval_seconds, start=start)

    assert grid.slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize(
    "interval_seconds, slots, expected_total_hours",
    [
        (900, 96, 24.0),  # 96 slots * 0.25 h = 24 h
        (900, 6, 1.5),  # 6 slots * 0.25 h = 1.5 h
        (3600, 24, 24.0),  # 24 slots * 1.0 h = 24 h
        (3600, 6, 6.0),  # 6 slots * 1.0 h = 6 h
    ],
)
def test_slot_duration_h_scales_to_horizon_length(interval_seconds, slots, expected_total_hours):
    grid = make_grid(interval_seconds, control_slots=slots)

    assert grid.control_slots * grid.slot_duration_h == pytest.approx(expected_total_hours)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_h_is_reciprocal_of_slots_per_hour(interval_seconds):
    grid = make_grid(interval_seconds)

    # slots per hour * hours per slot = 1 (4 * 0.25 = 1, 1 * 1.0 = 1)
    assert grid.slots_per_hour * grid.slot_duration_h == pytest.approx(1.0)


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 / 3600 = 0.25 h
        (3600, 1.0),  # 3600 / 3600 = 1.0 h
    ],
)
def test_slot_duration_h_matches_spacing_of_slot_starts(interval_seconds, expected_hours):
    grid = make_grid(interval_seconds)

    spacing_h = (grid.slot_start(1).timestamp() - grid.slot_start(0).timestamp()) / 3600

    assert spacing_h == pytest.approx(expected_hours)
    assert grid.slot_duration_h == pytest.approx(spacing_h)
