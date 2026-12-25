import math

import numpy as np
import pytest

from akkudoktoreos.devices.models.thermal import ThermalParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import ThermalResult, thermal_load_wh


def make_device(slots, slot_h=1.0, name="heat_pump"):
    states = 2
    return ThermalParams(
        initial_temperature_c=np.array([20.0, 20.0]),
        dynamics_a=np.tile(np.eye(states), (slots, 1, 1)),
        dynamics_b=np.full((slots, states), 0.001),
        dynamics_e=np.zeros((slots, states)),
        outdoor_c=np.full(slots, 5.0),
        slot_hours=np.full(slots, slot_h),
        comfort_min_c=np.full(slots, 19.0),
        comfort_max_c=np.full(slots, 23.0),
        operating_heat_w=np.tile(np.array([2000.0, 4000.0]), (slots, 1)),
        operating_electric_w=np.tile(np.array([500.0, 1200.0]), (slots, 1)),
        operating_count=np.full(slots, 2),
        capacity_wh_per_k=np.array([1000.0, 5000.0]),
        reference_temperature_c=np.full(slots, 21.0),
        name=name,
    )


def make_problem(slots, devices=1, slot_h=1.0, first_fraction=1.0, load=300.0):
    return PlanningProblem(
        slot_duration_h=slot_h,
        pv_wh=np.zeros(slots),
        load_wh=np.full(slots, load),
        import_price_per_wh=np.full(slots, 0.0003),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        thermal=tuple(make_device(slots, slot_h, f"hp{i}") for i in range(devices)),
        first_slot_fraction=first_fraction,
    )


def make_result(electric, start_slot=0, devices=1):
    electric = np.asarray(electric, dtype=float)
    n = len(electric)
    return ThermalResult(
        start_slot=start_slot,
        temperature_c=tuple(np.full((n + 1, 2), 20.0) for _ in range(devices)),
        heat_w=np.zeros((devices, n)),
        electric_wh=electric,
        share=np.zeros((devices, n)),
        under_kh=np.zeros(devices),
        over_kh=np.zeros(devices),
        protection_kh=np.zeros(devices),
        initial_share=(0.0,) * devices,
    )


def test_full_horizon_returns_electricity_per_slot():
    out = thermal_load_wh(make_problem(4), make_result([500.0, 0.0, 1200.0, 250.0]))
    # start_slot 0: every slot is simulated, so the energies carry over unchanged
    expected = np.array([500.0, 0.0, 1200.0, 250.0])
    assert isinstance(out, np.ndarray)
    assert out.shape == (4,)
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize(
    "start, electric, expected",
    [
        # 1 slot before the start + 4 simulated = 5 slots
        (1, [100.0, 200.0, 300.0, 400.0], [0.0, 100.0, 200.0, 300.0, 400.0]),
        # 3 slots before the start + 2 simulated = 5 slots
        (3, [700.0, 800.0], [0.0, 0.0, 0.0, 700.0, 800.0]),
        # 4 slots before the start + 1 simulated = 5 slots
        (4, [900.0], [0.0, 0.0, 0.0, 0.0, 900.0]),
    ],
)
def test_later_start_is_placed_at_its_slots_of_the_whole_horizon(start, electric, expected):
    out = thermal_load_wh(make_problem(5), make_result(electric, start_slot=start))
    assert out.shape == (5,)
    np.testing.assert_allclose(out, expected)


def test_combined_electricity_of_two_devices_is_not_counted_twice():
    # electric_wh holds one value per slot for both devices together:
    # slot 1 = 500 + 300 = 800, slot 2 = 1200 + 0 = 1200
    result = make_result([800.0, 1200.0], start_slot=1, devices=2)
    out = thermal_load_wh(make_problem(3, devices=2), result)
    np.testing.assert_allclose(out, [0.0, 800.0, 1200.0])


def test_energy_is_not_rescaled_by_slot_duration():
    out = thermal_load_wh(make_problem(3, slot_h=0.25), make_result([125.0, 300.0, 75.0]))
    # values are already Wh per slot, so no factor of 0.25 h applies
    np.testing.assert_allclose(out, [125.0, 300.0, 75.0])


def test_energy_is_not_rescaled_by_first_slot_fraction():
    out = thermal_load_wh(make_problem(3, first_fraction=0.5), make_result([250.0, 500.0, 600.0]))
    # slot 0 is already an energy in Wh; the fraction scales power limits only
    np.testing.assert_allclose(out, [250.0, 500.0, 600.0])


def test_base_load_is_not_included():
    out = thermal_load_wh(make_problem(3, load=10000.0), make_result([1.5, 2.5, 3.5]))
    # thermal devices only: 1.5, 2.5, 3.5 (not 10001.5, ...)
    np.testing.assert_allclose(out, [1.5, 2.5, 3.5])


def test_idle_devices_give_zero_over_whole_horizon():
    out = thermal_load_wh(make_problem(4), make_result([0.0, 0.0], start_slot=2))
    # 2 unsimulated + 2 idle slots = 4 zeros
    np.testing.assert_allclose(out, np.zeros(4))


def test_inputs_are_not_modified():
    problem = make_problem(3)
    result = make_result([400.0, 600.0], start_slot=1)
    thermal_load_wh(problem, result)
    np.testing.assert_array_equal(result.electric_wh, [400.0, 600.0])
    np.testing.assert_array_equal(problem.load_wh, [300.0, 300.0, 300.0])


def test_repeated_calls_give_the_same_result():
    problem = make_problem(3)
    result = make_result([400.0, 600.0], start_slot=1)
    first = np.array(thermal_load_wh(problem, result), copy=True)
    second = thermal_load_wh(problem, result)
    # both calls: [0, 400, 600]
    np.testing.assert_allclose(first, [0.0, 400.0, 600.0])
    np.testing.assert_allclose(second, [0.0, 400.0, 600.0])


# NOT SETTLED: the shape of ThermalResult.electric_wh is not given; these tests infer one total over all devices with length slots - start_slot, so is that right, or is it per device or already horizon-long?
# NOT SETTLED: the value for slots before start_slot is not stated; these tests infer 0 Wh because nothing is simulated there, so is that the intended value?
