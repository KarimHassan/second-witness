# NOT RUNNABLE AS DELIVERED, AND NOT EVIDENCE THAT THE FUNCTION IS CORRECT.
# The signature and documentation do not define the fields or constructors of
# PlanningProblem, Plan or SimulationResult, and I could not inspect them.
# Rather than invent them, I left one adapter, _build(), to be written against
# the real classes. Until then every test fails. The expected values come from
# the documentation alone.

from dataclasses import dataclass

import numpy as np
import pytest

from akkudoktoreos.optimization.solution import planned_import_w


@dataclass
class Scenario:
    """A one-slot case. Powers are means over the part of the slot still ahead."""

    slot_h: float = 1.0  # length of a whole slot [h]
    ahead_h: float = 1.0  # part of the first slot still ahead [h]
    household_w: float = 0.0
    pv_w: float = 0.0
    battery_charge_w: float = 0.0  # stationary battery, charged from PV
    ev_rated_w: float = 0.0  # rated charge power on the AC side, no losses
    ev_level: float = 0.0  # planned charge level, 0..1
    ev_energy_wh: float = 0.0  # energy charged in the slot until the vehicle is full
    appliance_first_slot_wh: float = 0.0  # cycle started right away by the plan


def _build(s: Scenario):
    """Return (problem, plan, simulation) for the scenario, using the real classes."""
    pytest.fail("_build() is not written: map Scenario onto the real input classes")


def _first_slot(s: Scenario) -> float:
    result = np.asarray(planned_import_w(*_build(s)))
    assert np.all(np.isfinite(result))
    return float(result[0])


def test_household_only_hour_slot():
    # 500 W household, no PV, no devices: mean import = 500 W
    assert _first_slot(Scenario(household_w=500)) == pytest.approx(500)


def test_household_only_quarter_hour_slot():
    # 1000 W * 0.25 h = 250 Wh; 250 Wh / 0.25 h = 1000 W
    s = Scenario(slot_h=0.25, ahead_h=0.25, household_w=1000)
    assert _first_slot(s) == pytest.approx(1000)


def test_pv_surplus_without_devices_imports_nothing():
    # max(500 - 3000, 0) = 0 W
    assert _first_slot(Scenario(household_w=500, pv_w=3000)) == pytest.approx(0)


def test_vehicle_charging_whole_slot():
    # 500 + 1.0 * 11000 = 11500 W
    s = Scenario(household_w=500, ev_rated_w=11000, ev_level=1.0, ev_energy_wh=11000)
    assert _first_slot(s) == pytest.approx(11500)


def test_vehicle_full_after_half_slot_counts_whole_slot():
    # 500 + 1.0 * 11000 = 11500 W, not the mean 500 + 5500 = 6000 W
    s = Scenario(household_w=500, ev_rated_w=11000, ev_level=1.0, ev_energy_wh=5500)
    assert _first_slot(s) == pytest.approx(11500)


def test_full_vehicle_uses_planned_level():
    # 500 + 0.5 * 11000 = 6000 W
    s = Scenario(household_w=500, ev_rated_w=11000, ev_level=0.5, ev_energy_wh=2750)
    assert _first_slot(s) == pytest.approx(6000)


def test_fed_in_pv_surplus_counts_against_corrected_load():
    # 500 + 11000 - 2000 = 9500 W
    s = Scenario(household_w=500, pv_w=2000, ev_rated_w=11000, ev_level=1.0, ev_energy_wh=5500)
    assert _first_slot(s) == pytest.approx(9500)


def test_stored_pv_surplus_counts_against_corrected_load():
    # PV surplus over household and mean vehicle load: 9000 - 500 - 5500 = 3000 W, stored.
    # Corrected: 500 + 11000 - 9000 = 2500 W
    s = Scenario(
        household_w=500,
        pv_w=9000,
        battery_charge_w=3000,
        ev_rated_w=11000,
        ev_level=1.0,
        ev_energy_wh=5500,
    )
    assert _first_slot(s) == pytest.approx(2500)


def test_corrected_slot_with_large_pv_is_not_negative():
    # max(500 + 11000 - 14000, 0) = 0 W
    s = Scenario(household_w=500, pv_w=14000, ev_rated_w=11000, ev_level=1.0, ev_energy_wh=5500)
    assert _first_slot(s) == pytest.approx(0)


def test_appliance_in_running_first_slot_is_counted_over_whole_slot():
    # 2000 Wh / 1 h = 2000 W, not 2000 Wh / 0.25 h = 8000 W
    s = Scenario(ahead_h=0.25, appliance_first_slot_wh=2000)
    assert _first_slot(s) == pytest.approx(2000)


# NOT SETTLED: in a first slot already running, is household load and PV surplus in a corrected appliance slot averaged over the part ahead or over the whole slot?
# NOT SETTLED: in a corrected slot, does planned battery discharge reduce the expected import, or is only PV surplus set against the load?
