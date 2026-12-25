# Coverage is limited. The constructors and fields of ApplianceParams, ApplianceSchedule and
# AppliancePlanInput were not given, so no cycle energy or run-in-progress energy can be set up.
# These tests check only the case "no planned cycle and no run in progress" for the queried
# appliance. Passing them is NOT evidence that the energy of a running appliance is correct.
# The unspecified objects are MagicMock placeholders, so no field names are guessed.
from unittest.mock import MagicMock

import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.kernel.problem import Plan, PlanningProblem
from akkudoktoreos.optimization.objective import ObjectiveSettings
from akkudoktoreos.optimization.request.grid import Forecasts, TimeGrid
from akkudoktoreos.optimization.request.task import PlanningTask
from akkudoktoreos.optimization.search.settings import SearchSettings, SearchSpace
from akkudoktoreos.optimization.solution import appliance_energy


def make_inputs(starts, slots=24, interval=3600):
    starts = np.array(starts, dtype=int)
    appliances, cycles = starts.shape
    zeros = np.zeros(slots)
    problem = PlanningProblem(
        slot_duration_h=interval / 3600,
        pv_wh=zeros.copy(),
        load_wh=zeros.copy(),
        import_price_per_wh=zeros.copy(),
        feed_in_tariff_per_wh=zeros.copy(),
        appliances=tuple(MagicMock() for _ in range(appliances)),
        appliance_cycles=(cycles,) * appliances,
    )
    start = pendulum.datetime(2025, 1, 1, tz="UTC")
    grid = TimeGrid(
        interval_seconds=interval,
        start=start,
        observation=start,
        origin=start,
        first=0,
        control_slots=slots,
        requested_tail_slots=0,
        prediction_hours=slots * interval // 3600,
        configured_tail_slots=0,
    )
    forecasts = Forecasts(
        pv_wh=zeros.copy(),
        load_wh=zeros.copy(),
        price_per_wh=zeros.copy(),
        tariff_per_wh=zeros.copy(),
        control_slots=slots,
    )
    task = PlanningTask(
        problem=problem,
        objective=ObjectiveSettings(),
        search=SearchSettings(),
        space=SearchSpace(appliances=tuple(MagicMock() for _ in range(appliances))),
        grid=grid,
        forecasts=forecasts,
        appliance_ids=tuple(f"appliance{i}" for i in range(appliances)),
        appliance_pinned_end_slots=(0,) * appliances,  # 0 = no run in progress
        appliance_inputs=tuple(MagicMock() for _ in range(appliances)),
    )
    plan = Plan(
        battery_grid_charge=np.zeros((0, slots)),
        battery_discharge_limit=np.zeros((0, slots)),
        battery_pv_charge=np.zeros((0, slots)),
        battery_export=np.zeros((0, slots)),
        vehicle_charge=np.zeros((0, slots)),
        appliance_starts=starts,
    )
    return task, plan


@pytest.mark.parametrize("slots, interval", [(24, 3600), (96, 900)])
def test_idle_appliance_uses_no_energy_in_any_slot(slots, interval):
    task, plan = make_inputs([[-1]], slots, interval)
    result = appliance_energy(task, plan, 0)
    assert isinstance(result, np.ndarray)
    # one value per slot; no cycle and no run in progress: 0 Wh + 0 Wh = 0 Wh
    np.testing.assert_array_equal(result, np.zeros(slots))


def test_several_unused_cycles_use_no_energy():
    task, plan = make_inputs([[-1, -1, -1]])
    # 3 cycles that do not run: 3 * 0 Wh = 0 Wh in each of the 24 slots
    np.testing.assert_array_equal(appliance_energy(task, plan, 0), np.zeros(24))


@pytest.mark.parametrize("starts, index", [([[-1], [3]], 0), ([[3], [-1]], 1)])
def test_other_appliance_cycle_is_not_counted(starts, index):
    task, plan = make_inputs(starts)
    # only the other appliance runs, so the queried one has 0 Wh in every slot
    np.testing.assert_array_equal(appliance_energy(task, plan, index), np.zeros(24))


def test_plan_is_not_modified():
    task, plan = make_inputs([[-1, -1], [-1, -1]])
    appliance_energy(task, plan, 1)
    # the input starts stay as given: all four are -1
    np.testing.assert_array_equal(plan.appliance_starts, np.full((2, 2), -1))


# NOT SETTLED: slot 0 with first_slot_fraction below 1, is the appliance energy there (from a new cycle or a run in progress) reduced to the part of the slot still ahead, or given for the whole slot?
# NOT SETTLED: with a forecast tail, does the returned array cover only the control slots, or also the tail slots into which a cycle or run in progress may extend?
