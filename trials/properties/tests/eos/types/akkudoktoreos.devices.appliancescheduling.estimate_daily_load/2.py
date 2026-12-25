import numpy as np
import pendulum
import pytest

from akkudoktoreos.devices.appliancescheduling import (
    AppliancePlanInput,
    ApplianceRun,
    ApplianceTimes,
    RunSeparation,
    estimate_daily_load,
)
from akkudoktoreos.devices.devicesabc import ConsumerScheduleMode
from akkudoktoreos.devices.settings.homeappliancesettings import HomeApplianceCommonSettings

TZ = "Europe/Berlin"
SLOT0 = pendulum.datetime(2026, 1, 5, 0, 0, tz=TZ)


def window(start="10:00", duration="8 hours", value=None):
    result = {"start_time": start, "duration": duration}
    if value is not None:
        result["value"] = value
    return result


def make_input(
    *,
    device_id="dishwasher",
    slot_h=1.0,
    total_slots=24,
    runs=(),
    separation=None,
    **overrides,
):
    kwargs = dict(
        device_id=device_id,
        consumption_wh=2000,
        duration_h=2,
        schedule_mode=ConsumerScheduleMode.DAILY,
    )
    if "cycle_time_windows" not in overrides:
        kwargs["time_windows"] = {"windows": [window()]}
    kwargs.update(overrides)
    settings = HomeApplianceCommonSettings(**kwargs)
    if separation is None:
        separation = RunSeparation(slots=2, after_now=3)
    return AppliancePlanInput(
        model=ApplianceTimes(settings, slot_h, total_slots),
        runs=tuple(runs),
        separation=separation,
    )


def expected(start_slot, end_slot, loads):
    """Build the expected array from {absolute slot: Wh}."""
    result = np.zeros(end_slot - start_slot)
    for slot, wh in loads.items():
        result[slot - start_slot] = wh
    return result


def check(actual, wanted):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == wanted.shape
    np.testing.assert_allclose(actual, wanted, atol=1e-6)


def test_no_appliances_gives_zero_load():
    # 48 - 24 = 24 slots, no load
    check(estimate_daily_load([], SLOT0, 24, 48), np.zeros(24))


def test_daily_run_repeats_at_earliest_start_each_day():
    result = estimate_daily_load([make_input()], SLOT0, 24, 72)
    # 2000 Wh / 2 slots = 1000; 10:00 is slot 24+10=34 and 48+10=58
    check(result, expected(24, 72, {34: 1000, 35: 1000, 58: 1000, 59: 1000}))


def test_slot0_not_at_midnight():
    slot0 = SLOT0.add(hours=6)
    result = estimate_daily_load([make_input()], slot0, 0, 48)
    # 10:00 - 06:00 = slot 4, next day 4+24 = 28; 2000/2 = 1000
    check(result, expected(0, 48, {4: 1000, 5: 1000, 28: 1000, 29: 1000}))


def test_range_cutting_through_a_run_keeps_the_part_inside():
    result = estimate_daily_load([make_input()], SLOT0, 35, 37)
    # run occupies slots 34 and 35; only slot 35 is in [35, 37)
    check(result, np.array([1000.0, 0.0]))


def test_quarter_hour_slots():
    item = make_input(slot_h=0.25, total_slots=96, duration_h=1)
    result = estimate_daily_load([item], SLOT0, 96, 192)
    # 2000 Wh / 4 slots = 500; 10:00 next day = 96 + 10*4 = 136
    check(result, expected(96, 192, {136: 500, 137: 500, 138: 500, 139: 500}))


def test_load_profile_one_value_per_slot():
    item = make_input(
        consumption_wh=None,
        duration_h=None,
        load_profile_power_w=[1000.0, 500.0],
        load_profile_interval_seconds=3600,
    )
    result = estimate_daily_load([item], SLOT0, 24, 48)
    # 1000 W * 1 h = 1000 Wh, 500 W * 1 h = 500 Wh
    check(result, expected(24, 48, {34: 1000, 35: 500}))


def test_load_profile_finer_than_slot_keeps_energy():
    item = make_input(
        consumption_wh=None,
        duration_h=None,
        load_profile_power_w=[4000.0, 2000.0, 1000.0, 1000.0],
        load_profile_interval_seconds=900,
    )
    result = estimate_daily_load([item], SLOT0, 24, 48)
    # (4000 + 2000 + 1000 + 1000) W * 0.25 h = 2000 Wh in one hourly slot
    check(result, expected(24, 48, {34: 2000}))


def test_loads_of_several_appliances_add_up():
    first = make_input()
    second = make_input(device_id="dryer", consumption_wh=3000, duration_h=3)
    result = estimate_daily_load([first, second], SLOT0, 24, 48)
    # 2000/2 = 1000 and 3000/3 = 1000; overlap in 34, 35 = 2000
    check(result, expected(24, 48, {34: 2000, 35: 2000, 36: 1000}))


def test_once_appliance_is_left_out():
    once = make_input(device_id="dryer", schedule_mode=ConsumerScheduleMode.ONCE)
    check(estimate_daily_load([once], SLOT0, 24, 72), np.zeros(48))


def test_once_appliance_does_not_add_to_daily_one():
    once = make_input(device_id="dryer", schedule_mode=ConsumerScheduleMode.ONCE)
    result = estimate_daily_load([once, make_input()], SLOT0, 24, 48)
    # only the daily one: 2000/2 = 1000 at 34, 35
    check(result, expected(24, 48, {34: 1000, 35: 1000}))


@pytest.mark.parametrize("gap, second_start", [(0, 9), (1, 10), (3, 12)])
def test_cycles_keep_minimum_gap(gap, second_start):
    item = make_input(
        cycle_time_windows={
            "windows": [window("07:00", "12 hours", 0), window("07:00", "12 hours", 1)]
        },
        min_cycle_gap_h=gap,
        separation=RunSeparation(slots=2 + gap, after_now=3 + gap),
    )
    result = estimate_daily_load([item], SLOT0, 24, 48)
    # cycle 0 at 24+7=31; cycle 1 at 31 + 2 h run + gap = 24 + second_start
    second = 24 + second_start
    check(result, expected(24, 48, {31: 1000, 32: 1000, second: 1000, second + 1: 1000}))


def test_cycles_use_their_own_windows():
    item = make_input(
        cycle_time_windows={
            "windows": [window("07:00", "5 hours", 0), window("17:00", "5 hours", 1)]
        }
    )
    result = estimate_daily_load([item], SLOT0, 24, 48)
    # 24+7 = 31 and 24+17 = 41; 2000/2 = 1000
    check(result, expected(24, 48, {31: 1000, 32: 1000, 41: 1000, 42: 1000}))


@pytest.mark.parametrize("policy", ["BEST_EFFORT", "STRICT"])
def test_deadline_does_not_cap_following_days(policy):
    item = make_input(deadline_datetime=SLOT0.add(hours=13), deadline_policy=policy)
    result = estimate_daily_load([item], SLOT0, 24, 72)
    # days 2 and 3 still run at 34 and 58
    check(result, expected(24, 72, {34: 1000, 35: 1000, 58: 1000, 59: 1000}))


def test_earliest_start_datetime_is_respected():
    item = make_input(earliest_start_datetime=SLOT0.add(days=1, hours=12))
    result = estimate_daily_load([item], SLOT0, 24, 72)
    # day 2 starts no earlier than 24+12 = 36; day 3 at 48+10 = 58
    check(result, expected(24, 72, {36: 1000, 37: 1000, 58: 1000, 59: 1000}))


def planned_runs():
    return (
        ApplianceRun(cycle=0, date=SLOT0.date(), allowed_starts=(10,)),
        ApplianceRun(cycle=0, date=SLOT0.add(days=1).date(), allowed_starts=(34,)),
    )


def test_planned_days_are_counted_by_default():
    item = make_input(total_slots=36, runs=planned_runs())
    result = estimate_daily_load([item], SLOT0, 36 - 12, 72)
    # day 2 at 34 and day 3 at 58
    check(result, expected(24, 72, {34: 1000, 35: 1000, 58: 1000, 59: 1000}))


def test_skip_planned_days_leaves_out_planned_cycle():
    item = make_input(total_slots=36, runs=planned_runs())
    result = estimate_daily_load([item], SLOT0, 24, 72, skip_planned_days=True)
    # day 2 is already planned, only day 3 at 48+10 = 58 remains
    check(result, expected(24, 72, {58: 1000, 59: 1000}))


def test_skip_planned_days_keeps_unplanned_day():
    item = make_input(total_slots=36, runs=planned_runs()[:1])
    result = estimate_daily_load([item], SLOT0, 24, 48, skip_planned_days=True)
    # only day 1 is planned, so day 2 at 34 stays
    check(result, expected(24, 48, {34: 1000, 35: 1000}))


def test_skip_planned_days_is_per_cycle():
    item = make_input(
        total_slots=36,
        cycle_time_windows={
            "windows": [window("07:00", "5 hours", 0), window("17:00", "5 hours", 1)]
        },
        runs=(ApplianceRun(cycle=0, date=SLOT0.add(days=1).date(), allowed_starts=(31,)),),
    )
    result = estimate_daily_load([item], SLOT0, 24, 48, skip_planned_days=True)
    # cycle 0 is planned; cycle 1 remains at 24+17 = 41
    check(result, expected(24, 48, {41: 1000, 42: 1000}))


def test_local_days_across_dst_change():
    slot0 = pendulum.datetime(2026, 3, 28, 0, 0, tz=TZ)
    result = estimate_daily_load([make_input()], slot0, 0, 71)
    # 28 March: slot 10; 29 March has 23 h: 24 + 9 = 33; 30 March: 24 + 23 + 10 = 57
    check(result, expected(0, 71, {10: 1000, 11: 1000, 33: 1000, 34: 1000, 57: 1000, 58: 1000}))


# LOOKS WRONG: load_profile_power_w is "mutually exclusive with consumption_wh/duration_h", yet those default to 3000 and 3; I would expect None defaults or a stated precedence, since a profile alone otherwise appears to conflict.
# LOOKS WRONG: num_cycles is "required when cycle_time_windows is None", yet the field has default 1 and says "Defaults to 1"; I would expect one of the two statements, not both.

# NOT SETTLED: with skip_planned_days, should a cycle on a horizon day that is already completed or in progress (so not in runs) be left out like a planned one, or estimated again?
