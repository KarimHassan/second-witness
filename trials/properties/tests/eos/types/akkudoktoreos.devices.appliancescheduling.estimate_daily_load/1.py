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
SLOT0 = pendulum.datetime(2025, 1, 6, 0, 0, tz=TZ)


def windows(*specs):
    """Build cycle time windows from (start_time, hours, cycle) tuples."""
    return {
        "windows": [
            {"start_time": start, "duration": f"{hours} hours", "value": cycle}
            for start, hours, cycle in specs
        ]
    }


def make_input(
    *,
    device_id="dishwasher",
    slot_h=1.0,
    total_slots=48,
    slot0=SLOT0,
    mode=ConsumerScheduleMode.DAILY,
    runs=(),
    gap_h=0,
    **kwargs,
):
    kwargs.setdefault("consumption_wh", 2000)
    kwargs.setdefault("duration_h", 2)
    kwargs.setdefault("cycle_time_windows", windows(("10:00", 12, 0)))
    settings = HomeApplianceCommonSettings(
        device_id=device_id, schedule_mode=mode, min_cycle_gap_h=gap_h, **kwargs
    )
    model = ApplianceTimes(settings, slot_h, total_slots)
    # run length (2 h) plus gap, in slots
    distance = int((2 + gap_h) / slot_h)
    return AppliancePlanInput(
        model=model,
        runs=tuple(runs),
        separation=RunSeparation(slots=distance, after_now=distance + 1),
    )


def expected_load(length, values):
    result = np.zeros(length)
    for index, value in values.items():
        result[index] = value
    return result


def check(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_daily_run_repeats_at_earliest_start_each_day():
    result = estimate_daily_load([make_input()], SLOT0, 48, 96)
    # 2000 Wh / 2 h * 1 h = 1000 Wh per slot
    # day 3: 48 + 10 = slot 58 -> indices 10, 11
    # day 4: 72 + 10 = slot 82 -> indices 34, 35
    check(result, expected_load(48, {10: 1000, 11: 1000, 34: 1000, 35: 1000}))


def test_range_cuts_runs_at_both_ends():
    result = estimate_daily_load([make_input()], SLOT0, 59, 83)
    # second slot of the run at 58 -> 59 - 59 = index 0
    # first slot of the run at 82 -> 82 - 59 = index 23
    check(result, expected_load(24, {0: 1000, 23: 1000}))


def test_quarter_hour_slots():
    item = make_input(slot_h=0.25, total_slots=96)
    result = estimate_daily_load([item], SLOT0, 96, 192)
    # 2000 Wh / 8 slots = 250 Wh per slot
    # 10:00 is 10 * 4 = slot 40 of the day -> indices 40..47
    check(result, expected_load(96, {i: 250 for i in range(40, 48)}))


def test_load_profile_shape_is_kept():
    item = make_input(
        consumption_wh=None,
        duration_h=None,
        load_profile_power_w=[400.0, 1200.0],
        load_profile_interval_seconds=3600,
    )
    result = estimate_daily_load([item], SLOT0, 48, 72)
    # 400 W * 1 h = 400 Wh, 1200 W * 1 h = 1200 Wh, starting at 10:00
    check(result, expected_load(24, {10: 400, 11: 1200}))


def test_once_appliance_is_left_out():
    item = make_input(mode=ConsumerScheduleMode.ONCE)
    result = estimate_daily_load([item], SLOT0, 48, 96)
    # no recurring schedule -> 0 Wh everywhere
    check(result, np.zeros(48))


def test_loads_of_several_appliances_add_up():
    first = make_input()
    second = make_input(device_id="washer", consumption_wh=1000)
    once = make_input(device_id="dryer", mode=ConsumerScheduleMode.ONCE)
    result = estimate_daily_load([first, second, once], SLOT0, 48, 72)
    # 2000 / 2 + 1000 / 2 = 1500 Wh per slot, the once appliance adds 0
    check(result, expected_load(24, {10: 1500, 11: 1500}))


def test_cycles_sharing_a_window_keep_the_minimum_gap():
    item = make_input(
        gap_h=1,
        cycle_time_windows=windows(("10:00", 12, 0), ("10:00", 12, 1)),
    )
    result = estimate_daily_load([item], SLOT0, 48, 72)
    # cycle 0: 10:00-12:00; gap 1 h; cycle 1: 13:00-15:00
    check(result, expected_load(24, {10: 1000, 11: 1000, 13: 1000, 14: 1000}))


def test_cycles_with_separate_windows():
    item = make_input(cycle_time_windows=windows(("07:00", 4, 0), ("17:00", 4, 1)))
    result = estimate_daily_load([item], SLOT0, 48, 72)
    # earliest starts 07:00 and 17:00, 1000 Wh per slot
    check(result, expected_load(24, {7: 1000, 8: 1000, 17: 1000, 18: 1000}))


def test_deadline_does_not_cap_following_days():
    item = make_input(deadline_datetime=SLOT0.add(hours=14))
    result = estimate_daily_load([item], SLOT0, 48, 96)
    # the deadline (day 1, 14:00) is for that run only; days 3 and 4 still run at 10:00
    check(result, expected_load(48, {10: 1000, 11: 1000, 34: 1000, 35: 1000}))


@pytest.mark.parametrize("skip, day2_wh", [(False, 1000), (True, 0)])
def test_planned_day_straddling_horizon_end(skip, day2_wh):
    run = ApplianceRun(cycle=0, date=SLOT0.add(days=1).date(), allowed_starts=(34, 35, 36))
    item = make_input(total_slots=40, runs=[run])
    result = estimate_daily_load([item], SLOT0, 24, 72, skip_planned_days=skip)
    # day 2: slot 24 + 10 = 34 -> indices 10, 11 (left out when skipped)
    # day 3: slot 48 + 10 = 58 -> indices 34, 35 (never planned)
    check(result, expected_load(48, {10: day2_wh, 11: day2_wh, 34: 1000, 35: 1000}))


def test_skip_planned_days_only_skips_the_planned_cycle():
    run = ApplianceRun(cycle=0, date=SLOT0.add(days=1).date(), allowed_starts=(31,))
    item = make_input(
        total_slots=36,
        runs=[run],
        cycle_time_windows=windows(("07:00", 4, 0), ("17:00", 4, 1)),
    )
    result = estimate_daily_load([item], SLOT0, 36, 48, skip_planned_days=True)
    # range is day 2 from 12:00; cycle 1 is not planned: 24 + 17 = 41 -> indices 5, 6
    check(result, expected_load(12, {5: 1000, 6: 1000}))


def test_days_are_local_days_across_dst_change():
    slot0 = pendulum.datetime(2025, 3, 29, 0, 0, tz=TZ)
    item = make_input(slot0=slot0, total_slots=24)
    result = estimate_daily_load([item], slot0, 24, 71)
    # Mar 30 has 23 h: 10:00 local is 9 h after midnight -> slot 24 + 9 = 33 -> index 9
    # Mar 31: 10:00 local -> slot 24 + 23 + 10 = 57 -> index 33
    check(result, expected_load(47, {9: 1000, 10: 1000, 33: 1000, 34: 1000}))


# LOOKS WRONG: ConsumerScheduleMode says DAILY "runs once per local calendar day", I would expect "once per day and cycle", because estimate_daily_load places each (day, cycle) run.
# LOOKS WRONG: settings docstring says num_cycles is required when cycle_time_windows is None, I would expect "optional", because the field defaults to 1.
# LOOKS WRONG: load_profile_power_w is "mutually exclusive with consumption_wh/duration_h", I would expect those to default to None, because their defaults 3000 and 3 would accompany every profile.

# NOT SETTLED: for a range that includes the current day, should cycles already completed or in progress (and so absent from runs) still be counted in the estimate?
