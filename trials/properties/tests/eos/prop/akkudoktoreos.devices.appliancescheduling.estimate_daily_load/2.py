# The documentation does not define AppliancePlanInput, and I have not seen its source.
# make_input() therefore matches constructor fields by likely names, and assumes hourly slots.
# An error or skip from that helper is a problem with this test setup, not evidence about the function.

import dataclasses
import enum
import inspect

import numpy as np
import pendulum
import pytest

from akkudoktoreos.config.configabc import TimeWindow, TimeWindowSequence
from akkudoktoreos.devices import appliancescheduling as module
from akkudoktoreos.devices.appliancescheduling import estimate_daily_load

TZ = "Europe/Berlin"
SLOT0 = pendulum.datetime(2025, 1, 6, 0, tz=TZ)


def schedule_value(name):
    for obj in vars(module).values():
        if isinstance(obj, type) and issubclass(obj, enum.Enum):
            if {"DAILY", "ONCE"} <= set(obj.__members__):
                return obj[name]
    return name


def make_input(
    device_id="washer",
    energy=2000.0,
    duration=2,
    start="10:00",
    hours=4,
    cycles=1,
    gap=0,
    schedule="DAILY",
    deadline_slot=None,
    planned_day=None,
):
    cls = module.AppliancePlanInput
    params = inspect.signature(cls).parameters
    values = {}

    def put(names, value, required=True):
        for name in names:
            if name in params:
                values[name] = value(name) if callable(value) else value
                return
        if required:
            pytest.fail(f"test setup: no field among {names}; fields are {list(params)}")

    window = TimeWindowSequence(
        windows=[TimeWindow(start_time=start, duration=f"{hours} hours")]
    )
    profile_names = [
        "profile_wh", "load_profile_wh", "load_wh", "slot_energy_wh", "energy_per_slot_wh",
    ]
    has_profile = any(n in params for n in profile_names)

    put(["device_id", "appliance_id", "id", "name"], device_id, False)
    put(profile_names, np.full(duration, energy / duration), False)
    put(["consumption_wh", "energy_wh"], energy, not has_profile)
    put(["duration_h", "duration_slots", "duration"], duration, not has_profile)
    put(["time_windows", "windows", "time_window"], window)
    put(["cycles", "cycles_per_day", "num_cycles", "runs"], cycles, cycles != 1)
    put(["min_cycle_gap_h", "min_gap_h", "min_gap_slots", "min_cycle_gap_slots", "gap_slots"],
        gap, gap != 0)
    put(["slot_duration_h"], 1, False)
    put(["slot_duration_sec", "slot_seconds"], 3600, False)

    if any(n in params for n in ["schedule", "recurrence", "repeat", "mode"]):
        put(["schedule", "recurrence", "repeat", "mode"], schedule_value(schedule))
    elif any(n in params for n in ["daily", "is_daily"]):
        put(["daily", "is_daily"], schedule == "DAILY")
    else:
        put(["once", "is_once"], schedule == "ONCE", schedule == "ONCE")

    if deadline_slot is not None:
        put(["deadline_slot", "deadline", "latest_end"],
            lambda n: deadline_slot if n.endswith("slot") else SLOT0.add(hours=deadline_slot))

    if planned_day is not None:
        if "planned_days" not in params:
            pytest.skip("test setup: representation of already planned cycles is unknown")
        values["planned_days"] = {planned_day}

    if dataclasses.is_dataclass(cls) or params:
        return cls(**values)
    pytest.fail("test setup: cannot construct AppliancePlanInput")


def expected(length, loads):
    result = np.zeros(length)
    for slot, wh in loads.items():
        result[slot] = wh
    return result


def test_single_run_at_window_start():
    result = estimate_daily_load([make_input()], SLOT0, 0, 24)
    assert isinstance(result, np.ndarray)
    # 2000 Wh / 2 h = 1000 Wh per slot; window opens 10:00 -> slots 10, 11
    np.testing.assert_allclose(result, expected(24, {10: 1000, 11: 1000}))


def test_run_repeats_every_day():
    result = estimate_daily_load([make_input()], SLOT0, 0, 72)
    # slots 10+24*d and 11+24*d for d = 0, 1, 2
    loads = {s: 1000 for s in (10, 11, 34, 35, 58, 59)}
    np.testing.assert_allclose(result, expected(72, loads))


def test_range_beyond_first_day_is_relative_to_start_slot():
    result = estimate_daily_load([make_input()], SLOT0, 33, 37)
    # slots 33..36; load in 34 and 35 -> indices 1 and 2
    np.testing.assert_allclose(result, [0, 1000, 1000, 0])


def test_range_cuts_through_run():
    result = estimate_daily_load([make_input()], SLOT0, 11, 14)
    # run covers slots 10, 11; only slot 11 is in range
    np.testing.assert_allclose(result, [1000, 0, 0])


def test_slot0_not_at_midnight():
    result = estimate_daily_load([make_input()], SLOT0.add(hours=6), 0, 24)
    # 10:00 - 06:00 = slot 4
    np.testing.assert_allclose(result, expected(24, {4: 1000, 5: 1000}))


def test_cycles_keep_minimum_gap():
    appliance = make_input(cycles=2, gap=3, hours=10)
    result = estimate_daily_load([appliance], SLOT0, 0, 24)
    # first run 10:00-12:00; 3 h gap; second run 15:00-17:00
    np.testing.assert_allclose(result, expected(24, {s: 1000 for s in (10, 11, 15, 16)}))


def test_appliances_add_up():
    washer = make_input()
    dryer = make_input(device_id="dryer", energy=600.0, duration=1, start="11:00")
    result = estimate_daily_load([washer, dryer], SLOT0, 0, 24)
    # slot 11: 1000 + 600 = 1600
    np.testing.assert_allclose(result, expected(24, {10: 1000, 11: 1600}))


def test_once_appliance_is_left_out():
    result = estimate_daily_load([make_input(schedule="ONCE")], SLOT0, 0, 48)
    # no recurring schedule -> 48 zeros
    np.testing.assert_allclose(result, np.zeros(48))


def test_deadline_does_not_cap_following_days():
    appliance = make_input(deadline_slot=14)
    result = estimate_daily_load([appliance], SLOT0, 24, 72)
    # days 2 and 3 relative to slot 24: 10, 11 and 34, 35
    np.testing.assert_allclose(result, expected(48, {s: 1000 for s in (10, 11, 34, 35)}))


def test_window_follows_local_time_across_dst():
    slot0 = pendulum.datetime(2025, 3, 29, 0, tz=TZ)
    result = estimate_daily_load([make_input()], slot0, 0, 47)
    # 29 March: slots 10, 11. 30 March skips 02:00, so 10:00 is 24 + 9 = slot 33
    np.testing.assert_allclose(result, expected(47, {s: 1000 for s in (10, 11, 33, 34)}))


def test_skip_planned_days_omits_only_the_planned_day():
    appliance = make_input(planned_day=SLOT0.date())
    result = estimate_daily_load([appliance], SLOT0, 0, 48, skip_planned_days=True)
    # day 1 is already planned; day 2 remains at slots 34, 35
    np.testing.assert_allclose(result, expected(48, {34: 1000, 35: 1000}))


def test_no_appliances_gives_zero_load():
    result = estimate_daily_load([], SLOT0, 5, 11)
    # 11 - 5 = 6 slots
    np.testing.assert_allclose(result, np.zeros(6))


# NOT SETTLED: the minimum gap between cycles may run from end to start or from start to start (these tests assume end to start); which is meant?
# NOT SETTLED: "inside its time window" may require the whole run to fit or only its start; must a run finish before the window closes?
