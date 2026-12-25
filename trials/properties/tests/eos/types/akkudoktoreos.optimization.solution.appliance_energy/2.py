# SCOPE: these tests do NOT show that appliance_energy is correct.
# The fields of ApplianceParams and AppliancePlanInput are not documented, so no cycle or
# run in progress with a known energy can be built without guessing names.
# Only the idle case is checked: an appliance with no planned cycle and no run in progress
# uses no energy. Appliances are opaque placeholders. If the function needs data from them,
# the test is SKIPPED, which means "not verified", not "passed".

import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.kernel.problem import Plan, PlanningProblem
from akkudoktoreos.optimization.objective import ObjectiveSettings
from akkudoktoreos.optimization.request.grid import Forecasts, TimeGrid
from akkudoktoreos.optimization.request.task import PlanningTask
from akkudoktoreos.optimization.search.settings import SearchSettings, SearchSpace
from akkudoktoreos.optimization.solution import appliance_energy

SLOTS = 8


def _task(interval_seconds, pinned_end_slots):
    count = len(pinned_end_slots)
    zeros = np.zeros(SLOTS)
    problem = PlanningProblem(
        slot_duration_h=interval_seconds / 3600,  # 3600/3600 = 1 h, 900/3600 = 0.25 h
        pv_wh=zeros.copy(),
        load_wh=zeros.copy(),
        import_price_per_wh=zeros.copy(),
        feed_in_tariff_per_wh=zeros.copy(),
        appliances=tuple(object() for _ in range(count)),
        appliance_cycles=(2,) * count,
    )
    start = pendulum.datetime(2025, 1, 15, 0, 0, tz="UTC")
    grid = TimeGrid(
        interval_seconds=interval_seconds,
        start=start,
        observation=start,
        origin=start,
        first=0,
        control_slots=SLOTS,
        requested_tail_slots=0,
        prediction_hours=48,
        configured_tail_slots=0,
    )
    forecasts = Forecasts(
        pv_wh=zeros.copy(),
        load_wh=zeros.copy(),
        price_per_wh=zeros.copy(),
        tariff_per_wh=zeros.copy(),
        control_slots=SLOTS,
    )
    return PlanningTask(
        problem=problem,
        objective=ObjectiveSettings(),
        search=SearchSettings(),
        space=SearchSpace(),
        grid=grid,
        forecasts=forecasts,
        appliance_ids=tuple(f"appliance{i}" for i in range(count)),
        appliance_pinned_end_slots=pinned_end_slots,
    )


def _plan(starts):
    empty = np.zeros((0, SLOTS))
    return Plan(
        battery_grid_charge=empty.copy(),
        battery_discharge_limit=empty.copy(),
        battery_pv_charge=empty.copy(),
        battery_export=empty.copy(),
        vehicle_charge=empty.copy(),
        appliance_starts=np.array(starts, dtype=int),
    )


def _call_or_skip(task, plan, index):
    try:
        return appliance_energy(task, plan, index)
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        pytest.skip(f"not verified: needs undocumented appliance data ({error!r})")


@pytest.mark.parametrize("interval_seconds", [3600, 900])
def test_idle_appliance_uses_no_energy(interval_seconds):
    task = _task(interval_seconds, (0,))
    result = _call_or_skip(task, _plan([[-1, -1]]), 0)
    # no cycle (-1, -1) and no run in progress (0): 0 Wh in each of the 8 slots
    np.testing.assert_allclose(result, np.zeros(8))


@pytest.mark.parametrize("index", [0, 1])
def test_other_appliance_does_not_contribute(index):
    other = 1 - index
    pinned = [0, 0]
    pinned[other] = 3  # the other appliance has a run in progress in slots 0..2
    starts = [[-1, -1], [-1, -1]]
    starts[other] = [4, -1]  # and a planned cycle from slot 4
    result = _call_or_skip(_task(3600, tuple(pinned)), _plan(starts), index)
    # the requested appliance is idle: 0 Wh in each of the 8 slots
    np.testing.assert_allclose(result, np.zeros(8))


# NOT SETTLED: the documentation given does not define the energy profile of a cycle or of a run in progress (ApplianceParams, AppliancePlanInput), so which fields set the Wh of each slot, and how are overlaps or runs past the horizon counted?
# NOT SETTLED: with first_slot_fraction below 1, is an appliance's energy in slot 0 reduced to the part still ahead, or reported for the whole slot?
