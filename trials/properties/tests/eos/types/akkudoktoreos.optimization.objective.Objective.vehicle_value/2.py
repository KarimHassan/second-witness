import numpy as np
import pytest

from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.objective import (
    Objective,
    ObjectiveSettings,
    TerminalValueSettings,
)

SLOTS = 24


def make_vehicle(initial_soc_pct=50.0, capacity_wh=60000.0, available=None):
    return StorageParams(
        capacity_wh=capacity_wh,
        initial_soc_pct=initial_soc_pct,
        min_soc_pct=0.0,
        max_discharge_power_w=0.0,
        max_charge_power_w=11000.0,
        is_vehicle=True,
        available=available,
    )


def make_problem(vehicles, first_slot_fraction=1.0):
    return PlanningProblem(
        slot_duration_h=1.0,
        pv_wh=np.zeros(SLOTS),
        load_wh=np.full(SLOTS, 500.0),
        import_price_per_wh=np.full(SLOTS, 0.0003),
        feed_in_tariff_per_wh=np.full(SLOTS, 0.00008),
        vehicles=tuple(vehicles),
        first_slot_fraction=first_slot_fraction,
    )


def assert_no_rows(value):
    assert isinstance(value, np.ndarray)
    assert value.ndim >= 1
    # no value steps configured, so number of rows = 0
    assert value.shape[0] == 0


def test_vehicle_value_has_no_rows_with_default_settings():
    # default settings have no targets, hence no value steps: 0 rows
    objective = Objective(make_problem([make_vehicle()]))
    assert_no_rows(objective.vehicle_value(0))


def test_vehicle_value_has_no_rows_with_explicit_none_target():
    # one vehicle, its target is None, hence no value steps: 0 rows
    settings = ObjectiveSettings(vehicle_targets=(None,))
    objective = Objective(make_problem([make_vehicle()]), settings)
    assert_no_rows(objective.vehicle_value(0))


@pytest.mark.parametrize("vehicle", [0, 1, 2])
def test_vehicle_value_has_no_rows_for_every_vehicle_without_target(vehicle):
    vehicles = [
        make_vehicle(capacity_wh=40000.0),
        make_vehicle(capacity_wh=60000.0),
        make_vehicle(capacity_wh=80000.0),
    ]
    settings = ObjectiveSettings(vehicle_targets=(None, None, None))
    objective = Objective(make_problem(vehicles), settings)
    # each of the 3 vehicles has no value steps: 0 rows
    assert_no_rows(objective.vehicle_value(vehicle))


@pytest.mark.parametrize("initial_soc_pct", [0.0, 35.0, 100.0])
def test_vehicle_value_has_no_rows_at_any_state_of_charge(initial_soc_pct):
    objective = Objective(make_problem([make_vehicle(initial_soc_pct=initial_soc_pct)]))
    # rows depend on value steps, not on stored energy: 0 rows
    assert_no_rows(objective.vehicle_value(0))


@pytest.mark.parametrize("mode", ["FIXED", "AUTO"])
def test_vehicle_value_is_not_created_by_the_battery_terminal_value(mode):
    settings = ObjectiveSettings(
        terminal_value=TerminalValueSettings(mode=mode, fixed_price_per_wh=0.0002),
        vehicle_targets=(None,),
    )
    objective = Objective(make_problem([make_vehicle()]), settings)
    # a terminal value price is not a vehicle value step: 0 rows
    assert_no_rows(objective.vehicle_value(0))


def test_vehicle_value_has_no_rows_with_partial_availability_and_first_slot():
    available = tuple(slot < 8 for slot in range(SLOTS))
    problem = make_problem([make_vehicle(available=available)], first_slot_fraction=0.5)
    objective = Objective(problem)
    # availability and a shortened slot 0 add no value steps: 0 rows
    assert_no_rows(objective.vehicle_value(0))


def test_vehicle_value_is_the_same_on_repeated_calls():
    objective = Objective(make_problem([make_vehicle()]))
    first = objective.vehicle_value(0)
    second = objective.vehicle_value(0)
    # same prepared objective and same vehicle: identical shape and contents (0 rows)
    assert_no_rows(first)
    np.testing.assert_array_equal(first, second)


# NOT SETTLED: the value returned with active value steps is only referred to `stored_energy_value`; what are its formula, units, row and column meanings, and shape?
# NOT SETTLED: "(active) value steps" is not defined; which setting supplies the steps, and what makes a step active at `vehicle_deadline`?
