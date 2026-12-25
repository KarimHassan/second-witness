import numpy as np
import pytest

from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.objective import (
    Objective,
    ObjectiveSettings,
    TerminalValueSettings,
)


def make_vehicle(capacity_wh=60000.0, initial_soc_pct=20.0):
    return StorageParams(
        capacity_wh=capacity_wh,
        initial_soc_pct=initial_soc_pct,
        min_soc_pct=0.0,
        max_discharge_power_w=0.0,
        is_vehicle=True,
    )


def make_problem(vehicles, slots=24, first_slot_fraction=1.0):
    return PlanningProblem(
        slot_duration_h=1.0,
        pv_wh=np.zeros(slots),
        load_wh=np.full(slots, 500.0),
        import_price_per_wh=np.full(slots, 0.0003),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        vehicles=vehicles,
        first_slot_fraction=first_slot_fraction,
    )


def assert_no_rows(value):
    assert isinstance(value, np.ndarray)
    assert value.ndim >= 1
    # no active value steps -> 0 rows
    assert value.shape[0] == 0


def test_default_settings_give_no_rows():
    objective = Objective(make_problem((make_vehicle(),)))

    assert_no_rows(objective.vehicle_value(0))


@pytest.mark.parametrize("targets", [(), (None,)])
def test_vehicle_without_target_gives_no_rows(targets):
    settings = ObjectiveSettings(vehicle_targets=targets)
    objective = Objective(make_problem((make_vehicle(),)), settings)

    assert_no_rows(objective.vehicle_value(0))


@pytest.mark.parametrize("vehicle", [0, 1])
def test_each_of_several_vehicles_without_target_gives_no_rows(vehicle):
    vehicles = (make_vehicle(60000.0, 20.0), make_vehicle(40000.0, 80.0))
    settings = ObjectiveSettings(vehicle_targets=(None, None))
    objective = Objective(make_problem(vehicles), settings)

    assert_no_rows(objective.vehicle_value(vehicle))


@pytest.mark.parametrize("initial_soc_pct", [0.0, 50.0, 100.0])
def test_stored_energy_alone_creates_no_value_rows(initial_soc_pct):
    objective = Objective(make_problem((make_vehicle(initial_soc_pct=initial_soc_pct),)))

    assert_no_rows(objective.vehicle_value(0))


def test_house_terminal_price_creates_no_vehicle_value_steps():
    settings = ObjectiveSettings(
        terminal_value=TerminalValueSettings(mode="FIXED", fixed_price_per_wh=0.0002),
        vehicle_targets=(None,),
    )
    objective = Objective(make_problem((make_vehicle(),)), settings)

    assert_no_rows(objective.vehicle_value(0))


def test_partial_first_slot_without_target_gives_no_rows():
    objective = Objective(make_problem((make_vehicle(),), first_slot_fraction=0.25))

    assert_no_rows(objective.vehicle_value(0))


def test_repeated_calls_give_the_same_empty_result():
    objective = Objective(make_problem((make_vehicle(),)))

    first = objective.vehicle_value(0)
    second = objective.vehicle_value(0)

    assert_no_rows(first)
    assert_no_rows(second)
    # same vehicle, same settings -> same shape
    assert first.shape == second.shape


# NOT SETTLED: the returned array's layout and units are only referred to `stored_energy_value`, which was not given; what are its rows and columns, is the energy in battery Wh or AC Wh, and is the value in EUR with which sign?
# NOT SETTLED: "(active) value steps" are not defined and no way to specify them was shown; which settings fields create them, what makes one active, and how is each step valued? These tests cover only the case with no rows, so they are no evidence that non-empty values are correct.
