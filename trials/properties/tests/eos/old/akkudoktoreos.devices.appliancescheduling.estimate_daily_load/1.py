# NOT A COMPLETE VERIFICATION: the documentation given does not define AppliancePlanInput.
# Its fields are not guessed here. Fill in build_input() from the class definition.
# Until then, every test that needs an appliance is SKIPPED, and only the empty-input
# tests run. Those alone are no evidence that the estimate is correct.

from dataclasses import dataclass

import numpy as np
import pendulum
import pytest

from akkudoktoreos.devices.appliancescheduling import estimate_daily_load

TZ = "Europe/Berlin"


@dataclass(frozen=True)
class Spec:
    """Neutral description of one appliance, using 1 h slots."""

    profile_wh: tuple  # energy in each consecutive running slot [Wh]
    window: tuple = (10, 18)  # local hours; a run must lie inside [from, to)
    daily: bool = True  # False: "once" appliance without recurring schedule
    cycles: int = 1  # runs per local day
    min_gap_h: int = 0  # idle hours between end of one cycle and start of the next
    deadline: object = None  # aware DateTime by which the current run must finish
    planned_starts: tuple = ()  # slot indices (from slot0) of already planned cycles


def build_input(spec, slot0):
    """Translate a Spec into an AppliancePlanInput. Must honour every Spec field."""
    pytest.skip("build_input() not filled in: AppliancePlanInput fields are undocumented")


def midnight(month=6, day=1):
    return pendulum.datetime(2026, month, day, tz=TZ)


def estimate(specs, start, end, slot0=None, **kwargs):
    slot0 = slot0 or midnight()
    inputs = [build_input(spec, slot0) for spec in specs]
    return estimate_daily_load(inputs, slot0, start, end, **kwargs)


def expected(length, values):
    result = np.zeros(length)
    for index, value in values.items():
        result[index] = value
    return result


def check(actual, wanted):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == wanted.shape
    np.testing.assert_allclose(actual, wanted)


def test_no_appliances_gives_zero_per_slot():
    check(estimate([], 0, 48), np.zeros(48))  # 48 - 0 = 48 slots, no load


def test_no_appliances_offset_range_length():
    check(estimate([], 30, 37), np.zeros(7))  # 37 - 30 = 7 slots


def test_run_placed_at_earliest_start_in_window():
    actual = estimate([Spec((1000, 500))], 0, 24)
    check(actual, expected(24, {10: 1000, 11: 500}))  # start 10:00 = slot 10


def test_daily_run_repeats_each_day():
    actual = estimate([Spec((1000, 500))], 0, 72)
    # starts 10, 10 + 24 = 34, 10 + 48 = 58
    check(actual, expected(72, {10: 1000, 11: 500, 34: 1000, 35: 500, 58: 1000, 59: 500}))


def test_range_beyond_first_day_is_relative_to_start_slot():
    actual = estimate([Spec((1000, 500))], 48, 72)
    check(actual, expected(24, {10: 1000, 11: 500}))  # 58 - 48 = 10, 59 - 48 = 11


def test_range_cutting_through_a_run():
    actual = estimate([Spec((1000, 500))], 11, 35)
    # slot 11 -> index 0 (500); slot 34 -> index 23 (1000); slot 35 is excluded
    check(actual, expected(24, {0: 500, 23: 1000}))


def test_cycles_keep_minimum_gap():
    actual = estimate([Spec((800,), cycles=2, min_gap_h=2)], 0, 24)
    # first occupies slot 10, ends 11:00; 11 + 2 = 13
    check(actual, expected(24, {10: 800, 13: 800}))


def test_loads_of_several_appliances_add_up():
    actual = estimate([Spec((1000, 500)), Spec((200,), window=(11, 15))], 0, 24)
    check(actual, expected(24, {10: 1000, 11: 700}))  # 500 + 200 = 700


def test_once_appliance_is_left_out():
    actual = estimate([Spec((1000,), daily=False)], 0, 72)
    check(actual, np.zeros(72))


def test_once_appliance_does_not_add_to_daily():
    actual = estimate([Spec((999,), daily=False), Spec((100,))], 0, 24)
    check(actual, expected(24, {10: 100}))  # only the daily 100 Wh


def test_deadline_does_not_cap_following_days():
    spec = Spec((600,), deadline=midnight().add(hours=14))
    actual = estimate([spec], 0, 72)
    # day 0 meets the deadline at 10; later days: 34 and 58
    check(actual, expected(72, {10: 600, 34: 600, 58: 600}))


def test_window_follows_local_time_across_spring_forward():
    actual = estimate([Spec((400,))], 0, 71, slot0=midnight(3, 28))
    # 29 March has 23 h: 10; 24 + 9 = 33; 24 + 23 + 10 = 57
    check(actual, expected(71, {10: 400, 33: 400, 57: 400}))


def test_window_follows_local_time_across_fall_back():
    actual = estimate([Spec((400,))], 0, 73, slot0=midnight(10, 24))
    # 25 October has 25 h: 10; 24 + 11 = 35; 24 + 25 + 10 = 59
    check(actual, expected(73, {10: 400, 35: 400, 59: 400}))


def test_planned_day_is_kept_by_default():
    actual = estimate([Spec((300,), planned_starts=(34,))], 24, 72)
    check(actual, expected(48, {10: 300, 34: 300}))  # 34 - 24 = 10, 58 - 24 = 34


def test_skip_planned_days_leaves_out_straddling_day():
    spec = Spec((300,), planned_starts=(34,))
    # horizon ends at slot 36, inside day 1, which already holds the planned run
    actual = estimate([spec], 36, 72, skip_planned_days=True)
    check(actual, expected(36, {22: 300}))  # only day 2: 58 - 36 = 22


# NOT SETTLED: the documentation gives neither the fields of AppliancePlanInput nor the slot length; how are power, window, recurrence, planned cycles and slot duration supplied?
# NOT SETTLED: with several cycles per day and only some already planned, does skip_planned_days drop the whole day or only the planned cycles, and where are the remaining ones placed?
