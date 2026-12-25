import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import initial_state


def make_problem(batteries=(), vehicles=(), slots=4, **kwargs):
    return PlanningProblem(
        slot_duration_h=kwargs.pop("slot_duration_h", 1.0),
        pv_wh=np.full(slots, 100.0),
        load_wh=np.full(slots, 200.0),
        import_price_per_wh=np.full(slots, 0.0003),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        batteries=batteries,
        vehicles=vehicles,
        **kwargs,
    )


def battery(capacity_wh, soc_pct, **kwargs):
    return StorageParams(capacity_wh=capacity_wh, initial_soc_pct=soc_pct, **kwargs)


def vehicle(capacity_wh, soc_pct, **kwargs):
    return StorageParams(
        capacity_wh=capacity_wh,
        initial_soc_pct=soc_pct,
        max_discharge_power_w=0.0,
        is_vehicle=True,
        **kwargs,
    )


def check(problem, expected):
    result = initial_state(problem)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, np.array(expected, dtype=float), rtol=1e-12, atol=1e-9)


def test_single_battery_percent_converted_to_wh():
    problem = make_problem(batteries=(battery(10000.0, 50.0),))
    # 10000 Wh * 50 / 100 = 5000 Wh
    check(problem, [5000.0])


def test_single_vehicle_without_battery():
    problem = make_problem(vehicles=(vehicle(60000.0, 25.0),))
    # 60000 Wh * 25 / 100 = 15000 Wh
    check(problem, [15000.0])


def test_batteries_come_before_vehicles_and_keep_their_order():
    problem = make_problem(
        batteries=(battery(10000.0, 30.0), battery(5000.0, 80.0)),
        vehicles=(vehicle(60000.0, 40.0), vehicle(40000.0, 10.0)),
    )
    # batteries: 10000 * 0.30 = 3000, 5000 * 0.80 = 4000
    # vehicles:  60000 * 0.40 = 24000, 40000 * 0.10 = 4000
    check(problem, [3000.0, 4000.0, 24000.0, 4000.0])


def test_empty_and_full_storage():
    problem = make_problem(
        batteries=(battery(8000.0, 0.0),),
        vehicles=(vehicle(50000.0, 100.0),),
    )
    # 8000 * 0 / 100 = 0; 50000 * 100 / 100 = 50000
    check(problem, [0.0, 50000.0])


def test_fractional_percent():
    problem = make_problem(batteries=(battery(12345.0, 33.3),))
    # 12345 * 33.3 / 100 = 4110.885 Wh
    check(problem, [4110.885])


def test_zero_capacity_battery_stores_nothing():
    problem = make_problem(
        batteries=(battery(0.0, 50.0), battery(2000.0, 50.0)),
    )
    # 0 * 0.50 = 0; 2000 * 0.50 = 1000
    check(problem, [0.0, 1000.0])


def test_no_storages_gives_empty_array():
    check(make_problem(), [])


def test_soc_is_relative_to_capacity_not_to_min_max_window():
    problem = make_problem(
        batteries=(battery(10000.0, 50.0, min_soc_pct=20.0, max_soc_pct=90.0),),
    )
    # state of charge 50 % of capacity: 10000 * 0.50 = 5000 Wh
    check(problem, [5000.0])


def test_efficiencies_do_not_change_stored_energy():
    problem = make_problem(
        batteries=(
            battery(10000.0, 60.0, charging_efficiency=0.7, discharging_efficiency=0.6),
        ),
    )
    # 10000 * 0.60 = 6000 Wh stored, before any conversion losses
    check(problem, [6000.0])


@pytest.mark.parametrize("slot_duration_h", [0.25, 1.0])
@pytest.mark.parametrize("first_slot_fraction", [0.1, 0.5, 1.0])
def test_independent_of_slot_duration_and_first_slot_fraction(slot_duration_h, first_slot_fraction):
    problem = make_problem(
        batteries=(battery(10000.0, 45.0),),
        vehicles=(vehicle(30000.0, 70.0),),
        slot_duration_h=slot_duration_h,
        first_slot_fraction=first_slot_fraction,
    )
    # 10000 * 0.45 = 4500; 30000 * 0.70 = 21000
    check(problem, [4500.0, 21000.0])


def test_inverter_mapping_does_not_reorder_batteries():
    problem = make_problem(
        batteries=(battery(4000.0, 25.0), battery(6000.0, 75.0)),
        inverters=(
            InverterParams(max_power_w=5000.0, battery_index=1),
            InverterParams(max_power_w=5000.0, battery_index=0),
        ),
    )
    # batteries order: 4000 * 0.25 = 1000, 6000 * 0.75 = 4500
    check(problem, [1000.0, 4500.0])


def test_integer_inputs_are_not_truncated():
    problem = make_problem(batteries=(battery(1001, 50),))
    # 1001 * 50 / 100 = 500.5 Wh
    check(problem, [500.5])


def test_repeated_calls_return_independent_results():
    problem = make_problem(batteries=(battery(10000.0, 50.0),))
    first = initial_state(problem)
    first[0] = -1.0
    # changing a returned array must not change the next result: 10000 * 0.50 = 5000
    check(problem, [5000.0])


# NOT SETTLED: an initial_soc_pct below min_soc_pct or above max_soc_pct may be returned as given or clipped to the window; should initial_state keep the measured value?
