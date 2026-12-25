import numpy as np
import pytest

from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import initial_state


def _problem(batteries=(), vehicles=(), slots=4, **kwargs):
    return PlanningProblem(
        slot_duration_h=1.0,
        pv_wh=np.full(slots, 100.0),
        load_wh=np.full(slots, 200.0),
        import_price_per_wh=np.full(slots, 0.0003),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        batteries=batteries,
        vehicles=vehicles,
        **kwargs,
    )


def _vehicle(capacity_wh, initial_soc_pct, **kwargs):
    return StorageParams(
        capacity_wh=capacity_wh,
        initial_soc_pct=initial_soc_pct,
        max_discharge_power_w=0.0,
        is_vehicle=True,
        **kwargs,
    )


def _check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-9)


def test_single_battery_percent_is_converted_to_wh():
    battery = StorageParams(capacity_wh=10000.0, initial_soc_pct=50.0)
    # 10000 Wh * 50 / 100 = 5000 Wh
    _check(initial_state(_problem(batteries=(battery,))), [5000.0])


def test_single_vehicle_without_batteries():
    # 60000 Wh * 25 / 100 = 15000 Wh
    _check(initial_state(_problem(vehicles=(_vehicle(60000.0, 25.0),))), [15000.0])


def test_batteries_come_before_vehicles_in_given_order():
    batteries = (
        StorageParams(capacity_wh=8000.0, initial_soc_pct=75.0),
        StorageParams(capacity_wh=5000.0, initial_soc_pct=10.0),
    )
    vehicles = (_vehicle(40000.0, 80.0), _vehicle(77000.0, 30.0))
    expected = [
        6000.0,  # battery 0: 8000 * 75 / 100
        500.0,  # battery 1: 5000 * 10 / 100
        32000.0,  # vehicle 0: 40000 * 80 / 100
        23100.0,  # vehicle 1: 77000 * 30 / 100
    ]
    _check(initial_state(_problem(batteries=batteries, vehicles=vehicles)), expected)


def test_fractional_percentage():
    battery = StorageParams(capacity_wh=9600.0, initial_soc_pct=12.5)
    # 9600 * 12.5 / 100 = 1200 Wh
    _check(initial_state(_problem(batteries=(battery,))), [1200.0])


@pytest.mark.parametrize(
    "soc_pct, expected_wh",
    [
        (0.0, 0.0),  # 12000 * 0 / 100
        (1.0, 120.0),  # 12000 * 1 / 100
        (100.0, 12000.0),  # 12000 * 100 / 100
    ],
)
def test_range_of_initial_soc(soc_pct, expected_wh):
    battery = StorageParams(capacity_wh=12000.0, initial_soc_pct=soc_pct)
    _check(initial_state(_problem(batteries=(battery,))), [expected_wh])


def test_soc_is_relative_to_full_capacity_not_usable_window():
    battery = StorageParams(
        capacity_wh=10000.0, initial_soc_pct=50.0, min_soc_pct=20.0, max_soc_pct=90.0
    )
    # 10000 * 50 / 100 = 5000 Wh, independent of the 20..90 % window
    _check(initial_state(_problem(batteries=(battery,))), [5000.0])


def test_efficiencies_do_not_change_the_stored_energy():
    battery = StorageParams(
        capacity_wh=10000.0,
        initial_soc_pct=40.0,
        charging_efficiency=0.5,
        discharging_efficiency=0.6,
    )
    # 10000 * 40 / 100 = 4000 Wh
    _check(initial_state(_problem(batteries=(battery,))), [4000.0])


def test_first_slot_fraction_does_not_scale_the_state():
    battery = StorageParams(capacity_wh=10000.0, initial_soc_pct=60.0)
    problem = _problem(batteries=(battery,), first_slot_fraction=0.25)
    # 10000 * 60 / 100 = 6000 Wh; the fraction scales power limits only
    _check(initial_state(problem), [6000.0])


def test_zero_capacity_battery_stores_nothing():
    batteries = (
        StorageParams(capacity_wh=0.0, initial_soc_pct=50.0),
        StorageParams(capacity_wh=2000.0, initial_soc_pct=50.0),
    )
    expected = [
        0.0,  # 0 * 50 / 100
        1000.0,  # 2000 * 50 / 100
    ]
    _check(initial_state(_problem(batteries=batteries)), expected)


def test_no_storages_gives_empty_state():
    _check(initial_state(_problem()), [])
