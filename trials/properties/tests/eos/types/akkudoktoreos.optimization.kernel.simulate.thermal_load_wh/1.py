import numpy as np
import pytest

from akkudoktoreos.devices.models.thermal import ThermalParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import ThermalResult, thermal_load_wh

# Reading of the documentation used throughout:
# - ThermalResult.electric_wh is one series over the simulated slots
#   (start_slot .. slots - 1). Unlike heat_w and share, it has no device axis.
# - The return value has one value for every slot of the horizon.
# - Slots before start_slot are not simulated, so they carry no thermal electricity.


def _device(slots, name="heat_pump"):
    return ThermalParams(
        initial_temperature_c=np.array([20.0, 20.0]),
        dynamics_a=np.tile(np.eye(2), (slots, 1, 1)),
        dynamics_b=np.zeros((slots, 2)),
        dynamics_e=np.zeros((slots, 2)),
        outdoor_c=np.full(slots, 5.0),
        slot_hours=np.ones(slots),
        comfort_min_c=np.full(slots, 19.0),
        comfort_max_c=np.full(slots, 23.0),
        operating_heat_w=np.tile([1000.0, 2000.0], (slots, 1)),
        operating_electric_w=np.tile([300.0, 700.0], (slots, 1)),
        operating_count=np.full(slots, 2),
        capacity_wh_per_k=np.array([1000.0, 5000.0]),
        reference_temperature_c=np.full(slots, 20.0),
        name=name,
    )


def _problem(slots, devices=1, first_slot_fraction=1.0, load_wh=500.0):
    return PlanningProblem(
        slot_duration_h=1.0,
        pv_wh=np.zeros(slots),
        load_wh=np.full(slots, load_wh),
        import_price_per_wh=np.full(slots, 0.0003),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        thermal=tuple(_device(slots, f"hp{i}") for i in range(devices)),
        first_slot_fraction=first_slot_fraction,
    )


def _result(start_slot, electric_wh, devices=1):
    electric = np.asarray(electric_wh, dtype=float)
    count = electric.size
    return ThermalResult(
        start_slot=start_slot,
        temperature_c=tuple(np.full((count + 1, 2), 20.0) for _ in range(devices)),
        heat_w=np.zeros((devices, count)),
        electric_wh=electric,
        share=np.zeros((devices, count)),
        under_kh=np.zeros(devices),
        over_kh=np.zeros(devices),
        protection_kh=np.zeros(devices),
        initial_share=(0.0,) * devices,
    )


def test_full_horizon_returns_electricity_per_slot():
    load = thermal_load_wh(_problem(4), _result(0, [300.0, 0.0, 700.0, 150.0]))
    # start_slot 0: all 4 slots are simulated, values are taken as they are
    np.testing.assert_allclose(load, [300.0, 0.0, 700.0, 150.0])


@pytest.mark.parametrize(
    "start_slot, electric, expected",
    [
        # 1 slot before the start, then 3 simulated: [0] + [100, 200, 300]
        (1, [100.0, 200.0, 300.0], [0.0, 100.0, 200.0, 300.0]),
        # 2 slots before the start, then 2 simulated: [0, 0] + [400, 500]
        (2, [400.0, 500.0], [0.0, 0.0, 400.0, 500.0]),
        # 3 slots before the start, then 1 simulated: [0, 0, 0] + [600]
        (3, [600.0], [0.0, 0.0, 0.0, 600.0]),
    ],
)
def test_later_start_is_placed_at_its_horizon_slots(start_slot, electric, expected):
    load = thermal_load_wh(_problem(4), _result(start_slot, electric))
    np.testing.assert_allclose(load, expected)


def test_result_has_one_value_per_slot_of_whole_horizon():
    load = thermal_load_wh(_problem(48), _result(10, np.full(38, 250.0)))
    # horizon = 48 slots; simulated = 48 - 10 = 38 slots
    assert isinstance(load, np.ndarray)
    assert load.shape == (48,)
    # 38 slots * 250 Wh = 9500 Wh
    assert load.sum() == pytest.approx(9500.0)


def test_total_of_several_devices_is_not_counted_again():
    # electric_wh already holds the sum of both devices, e.g. [100+50, 200+25, 0+75]
    load = thermal_load_wh(_problem(3, devices=2), _result(0, [150.0, 225.0, 75.0], devices=2))
    np.testing.assert_allclose(load, [150.0, 225.0, 75.0])


def test_base_load_is_not_included():
    load = thermal_load_wh(_problem(3, load_wh=10000.0), _result(1, [20.0, 30.0]))
    # thermal devices only: [0, 20, 30], without the 10000 Wh base load
    np.testing.assert_allclose(load, [0.0, 20.0, 30.0])


def test_partial_first_slot_energy_is_not_scaled_again():
    load = thermal_load_wh(_problem(3, first_slot_fraction=0.5), _result(0, [200.0, 400.0, 600.0]))
    # electric_wh is already energy [Wh] per slot: 200 stays 200, not 200 * 0.5
    np.testing.assert_allclose(load, [200.0, 400.0, 600.0])


def test_fractional_energies_are_preserved_with_integer_like_base_load():
    load = thermal_load_wh(_problem(3, load_wh=500), _result(1, [0.25, 1234.75]))
    # [0] + [0.25, 1234.75]
    np.testing.assert_allclose(load, [0.0, 0.25, 1234.75])


def test_inputs_are_not_modified():
    problem = _problem(4)
    result = _result(2, [11.0, 22.0])
    thermal_load_wh(problem, result)
    np.testing.assert_array_equal(result.electric_wh, [11.0, 22.0])
    np.testing.assert_array_equal(problem.load_wh, [500.0, 500.0, 500.0, 500.0])


def test_repeated_calls_give_the_same_load():
    problem = _problem(3)
    result = _result(1, [40.0, 50.0])
    first = np.array(thermal_load_wh(problem, result), copy=True)
    second = thermal_load_wh(problem, result)
    # both calls: [0, 40, 50]
    np.testing.assert_allclose(first, [0.0, 40.0, 50.0])
    np.testing.assert_allclose(second, [0.0, 40.0, 50.0])


# NOT SETTLED: ThermalResult.electric_wh has no stated shape (these tests take it as the 1-D total of length slots - start_slot); is that right, or is it per device or over the whole horizon?
