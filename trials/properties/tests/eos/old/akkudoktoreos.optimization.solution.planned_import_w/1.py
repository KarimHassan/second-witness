# NOT RUNNABLE AS EVIDENCE YET: every test below SKIPS until build_inputs() is written.
# The signature and docstring do not say how PlanningProblem, Plan or SimulationResult
# are constructed or which fields they have, and I could not inspect them here.
# Invented field names would make failures (or mock-based passes) meaningless.
# A skipped test says nothing about whether the function is correct.
#
# The scenarios and expected values come from the docstring alone. build_inputs()
# must translate each Scenario into real library objects, without using
# planned_import_w itself. All slots last 1 h, so W and Wh per slot are numerically equal.

from dataclasses import dataclass

import numpy as np
import pytest

from akkudoktoreos.optimization.solution import planned_import_w


@dataclass
class Scenario:
    """One-slot physical situation. All powers are means over the slot [W]."""

    grid_import_w: float  # simulated mean grid import
    grid_export_w: float = 0.0  # simulated mean feed-in
    load_w: float = 0.0  # household load, without vehicle and appliance
    pv_w: float = 0.0
    battery_charge_w: float = 0.0  # stationary battery, AC side, no losses
    ev_mean_w: float = 0.0  # simulated mean vehicle charge power
    ev_rated_w: float = 0.0
    ev_level: float = 0.0  # planned charge level, fraction of rated power
    ev_full_within_slot: bool = False
    appliance_first_slot_wh: float = 0.0
    # None: the slot has not started yet. Otherwise the part of the first slot still ahead [h].
    remaining_h: float | None = None
    appliance_starts_now: bool = False


def build_inputs(scenario: Scenario):
    """Return (problem, plan, simulation) for the scenario."""
    pytest.skip("build_inputs() is not written: input types are not documented")


def result_for(scenario: Scenario) -> np.ndarray:
    result = planned_import_w(*build_inputs(scenario))
    assert isinstance(result, np.ndarray)
    return result


def test_uncorrected_slot_is_mean_import():
    # load 1200, no PV, vehicle or appliance: import = 1200
    result = result_for(Scenario(grid_import_w=1200.0, load_w=1200.0))
    assert result[0] == pytest.approx(1200.0)


def test_uncorrected_surplus_slot_has_no_import():
    # load 400 - PV 2000 = -1600: all fed in, import = 0
    result = result_for(
        Scenario(grid_import_w=0.0, grid_export_w=1600.0, load_w=400.0, pv_w=2000.0)
    )
    assert result[0] == pytest.approx(0.0)


def test_vehicle_charging_whole_slot_is_not_corrected():
    # load 400 + vehicle mean 5500 = 5900
    result = result_for(
        Scenario(
            grid_import_w=5900.0,
            load_w=400.0,
            ev_mean_w=5500.0,
            ev_rated_w=11000.0,
            ev_level=0.5,
        )
    )
    assert result[0] == pytest.approx(5900.0)


def test_vehicle_full_within_slot_counts_at_planned_level():
    # vehicle mean: 5500 * 1/4 = 1375; mean import: 400 + 1375 = 1775
    # expected: 400 + 11000 * 0.5 = 5900
    result = result_for(
        Scenario(
            grid_import_w=1775.0,
            load_w=400.0,
            ev_mean_w=1375.0,
            ev_rated_w=11000.0,
            ev_level=0.5,
            ev_full_within_slot=True,
        )
    )
    assert result[0] == pytest.approx(5900.0)


def test_vehicle_correction_counts_fed_in_surplus_against_load():
    # net mean: 400 + 1375 - 2000 = -225: import 0, export 225
    # expected: 400 + 5500 - 2000 = 3900
    result = result_for(
        Scenario(
            grid_import_w=0.0,
            grid_export_w=225.0,
            load_w=400.0,
            pv_w=2000.0,
            ev_mean_w=1375.0,
            ev_rated_w=11000.0,
            ev_level=0.5,
            ev_full_within_slot=True,
        )
    )
    assert result[0] == pytest.approx(3900.0)


def test_vehicle_correction_counts_stored_surplus_against_load():
    # surplus 225 goes into the battery instead of the grid: import 0, export 0
    # expected: 400 + 5500 - 2000 = 3900
    result = result_for(
        Scenario(
            grid_import_w=0.0,
            load_w=400.0,
            pv_w=2000.0,
            battery_charge_w=225.0,
            ev_mean_w=1375.0,
            ev_rated_w=11000.0,
            ev_level=0.5,
            ev_full_within_slot=True,
        )
    )
    assert result[0] == pytest.approx(3900.0)


def test_appliance_in_running_first_slot_is_counted_over_whole_slot():
    # 0.25 h ahead, first slot energy 1000 Wh
    # mean over the part ahead: 400 + 1000 / 0.25 = 4400
    # expected: 400 + 1000 / 1 h = 1400
    result = result_for(
        Scenario(
            grid_import_w=4400.0,
            load_w=400.0,
            appliance_first_slot_wh=1000.0,
            remaining_h=0.25,
            appliance_starts_now=True,
        )
    )
    assert result[0] == pytest.approx(1400.0)


# LOOKS WRONG: both corrections are said to be for loads drawing more than their slot mean, but counting the appliance's energy over a whole slot instead of the part ahead lowers its power; I would expect the introduction to describe this case separately.

# NOT SETTLED: when PV surplus exceeds the corrected load, should the result be 0 or the negative net exchange?
# NOT SETTLED: in a corrected slot, do battery discharge and grid charging of the battery remain in the net exchange, or does only stored PV surplus involve the battery?
