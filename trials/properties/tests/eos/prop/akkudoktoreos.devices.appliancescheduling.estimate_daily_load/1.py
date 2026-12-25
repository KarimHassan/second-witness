# NOTE, UNVERIFIED SETUP: the documentation given does not define AppliancePlanInput, and
# the source could not be inspected. The field names and types in `make_input` are
# assumptions, as are 1-hour slots. If construction fails (TypeError, ImportError,
# AttributeError), that is an error in this test setup and says nothing about the function.
# Correct `make_input` to match the real class; the expected values do not depend on its
# field names. Until then, these tests are not evidence about the function.

import numpy as np
import pendulum
import pytest

from akkudoktoreos.devices.appliancescheduling import (
    AppliancePlanInput,
    estimate_daily_load,
)

TZ = "Europe/Berlin"


def midnight(month=1, day=15):
    return pendulum.datetime(2025, month, day, 0, 0, tz=TZ)


def make_input(
    device_id="washer",
    profile=(500.0, 300.0),  # Wh in each 1 h slot of one cycle
    window=(10, 14),  # local hours in which a cycle must start and finish
    cycles=1,
    min_gap_slots=0,
    daily=True,
    deadline_slot=None,
    planned_starts=(),
):
    """The only place that depends on the AppliancePlanInput constructor (assumed)."""
    from akkudoktoreos.utils.datetimeutil import (
        TimeWindow,
        TimeWindowSequence,
        to_duration,
        to_time,
    )

    windows = TimeWindowSequence(
        windows=[
            TimeWindow(
                start_time=to_time(f"{window[0]:02d}:00"),
                duration=to_duration(f"{window[1] - window[0]} hours"),
            )
        ]
    )
    return AppliancePlanInput(
        device_id=device_id,
        profile_wh=np.array(profile, dtype=float),
        time_windows=windows,
        cycles=cycles,
        min_gap_slots=min_gap_slots,
        daily=daily,
        deadline_slot=deadline_slot,
        planned_starts=list(planned_starts),
    )


def expected(length, entries):
    out = np.zeros(length)
    for index, value in entries.items():
        out[index] = value
    return out


def check(actual, wanted):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == wanted.shape
    np.testing.assert_allclose(actual, wanted)


def test_no_appliances_gives_zero_load():
    # 30 - 6 = 24 slots, no appliance means 0 Wh in each
    check(estimate_daily_load([], midnight(), 6, 30), np.zeros(24))


def test_daily_run_at_earliest_start_on_each_day():
    result = estimate_daily_load([make_input()], midnight(), 0, 48)
    # day 0: 10:00 -> slots 10, 11; day 1: 24 + 10 = 34, 35
    check(result, expected(48, {10: 500, 11: 300, 34: 500, 35: 300}))


def test_result_is_relative_to_start_slot():
    result = estimate_daily_load([make_input()], midnight(), 24, 48)
    # slot 34 - 24 = index 10, slot 35 - 24 = index 11
    check(result, expected(24, {10: 500, 11: 300}))


def test_far_beyond_first_day():
    result = estimate_daily_load([make_input()], midnight(), 240, 264)
    # day 10 starts at slot 240; 10:00 is index 10
    check(result, expected(24, {10: 500, 11: 300}))


def test_range_starting_inside_a_run_keeps_the_remainder():
    result = estimate_daily_load([make_input()], midnight(), 35, 40)
    # run occupies slots 34 (500) and 35 (300); only slot 35 is in range
    check(result, expected(5, {0: 300}))


def test_once_appliance_is_left_out():
    result = estimate_daily_load([make_input(daily=False)], midnight(), 0, 72)
    # no recurring schedule -> 0 Wh everywhere
    check(result, np.zeros(72))


def test_cycles_keep_minimum_gap():
    appliance = make_input(profile=(100.0, 200.0), window=(10, 20), cycles=2, min_gap_slots=1)
    result = estimate_daily_load([appliance], midnight(), 24, 48)
    # cycle 1: indices 10, 11; one free slot at 12; cycle 2: indices 13, 14
    check(result, expected(24, {10: 100, 11: 200, 13: 100, 14: 200}))


def test_loads_of_two_appliances_add_up():
    first = make_input()
    second = make_input(device_id="dryer", profile=(1000.0,), window=(11, 15))
    result = estimate_daily_load([first, second], midnight(), 24, 48)
    # index 10: 500; index 11: 300 + 1000 = 1300
    check(result, expected(24, {10: 500, 11: 1300}))


def test_deadline_does_not_cap_following_days():
    appliance = make_input(deadline_slot=14)
    result = estimate_daily_load([appliance], midnight(), 24, 72)
    # day 1: 34 - 24 = 10, 11; day 2: 58 - 24 = 34, 35
    check(result, expected(48, {10: 500, 11: 300, 34: 500, 35: 300}))


def test_planned_day_is_skipped_when_requested():
    appliance = make_input(planned_starts=[10])
    result = estimate_daily_load([appliance], midnight(), 0, 48, skip_planned_days=True)
    # day 0 already planned -> omitted; day 1 remains at slots 34, 35
    check(result, expected(48, {34: 500, 35: 300}))


def test_planned_day_is_kept_by_default():
    appliance = make_input(planned_starts=[10])
    result = estimate_daily_load([appliance], midnight(), 0, 48)
    # skip_planned_days defaults to False -> both days count
    check(result, expected(48, {10: 500, 11: 300, 34: 500, 35: 300}))


def test_windows_follow_local_time_when_slot0_is_not_midnight():
    slot0 = midnight().add(hours=6)
    result = estimate_daily_load([make_input()], slot0, 18, 42)
    # next day's 10:00 is 28 h after 06:00 -> slot 28, index 28 - 18 = 10
    check(result, expected(24, {10: 500, 11: 300}))


@pytest.mark.parametrize(
    "slot0, starts",
    [
        # spring forward 30 March: 10, 24 + 9 = 33, 24 + 23 + 10 = 57
        (midnight(3, 29), (10, 33, 57)),
        # fall back 26 October: 10, 24 + 11 = 35, 24 + 25 + 10 = 59
        (midnight(10, 25), (10, 35, 59)),
    ],
)
def test_daylight_saving_change_keeps_local_start_time(slot0, starts):
    result = estimate_daily_load([make_input()], slot0, 0, 72)
    entries = {}
    for start in starts:
        entries[start] = 500  # first hour of the cycle
        entries[start + 1] = 300  # second hour of the cycle
    check(result, expected(72, entries))


# NOT SETTLED: The slot length is neither a parameter nor stated here; is a slot always 1 h, or does AppliancePlanInput define it?
# NOT SETTLED: When slot0 falls inside or after today's window, should today's run be placed at the first remaining start or left out?
