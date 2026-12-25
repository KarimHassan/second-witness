import numpy as np
import pytest

from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.terminalvalue import highest_soc_wh


def _battery(capacity_wh, initial_soc_pct, max_soc_pct, min_soc_pct=0.0, **kwargs):
    return StorageParams(
        capacity_wh=capacity_wh,
        initial_soc_pct=initial_soc_pct,
        max_soc_pct=max_soc_pct,
        min_soc_pct=min_soc_pct,
        **kwargs,
    )


def _pool(batteries):
    """Combined battery whose capacity and SoC energies are the sums of its members'."""
    capacity = sum(b.capacity_wh for b in batteries)
    return StorageParams(
        capacity_wh=capacity,
        initial_soc_pct=sum(b.capacity_wh * b.initial_soc_pct for b in batteries) / capacity,
        min_soc_pct=sum(b.capacity_wh * b.min_soc_pct for b in batteries) / capacity,
        max_soc_pct=sum(b.capacity_wh * b.max_soc_pct for b in batteries) / capacity,
    )


def test_single_battery_below_ceiling():
    batteries = (_battery(10000.0, 50.0, 90.0),)
    # ceiling 10000 * 0.90 = 9000; nothing above it at the start
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(9000.0)


def test_single_battery_above_ceiling():
    batteries = (_battery(10000.0, 95.0, 80.0),)
    # ceiling 8000 + excess (0.95 - 0.80) * 10000 = 1500 -> 9500
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(9500.0)


def test_single_battery_starting_at_ceiling():
    batteries = (_battery(8000.0, 75.0, 75.0),)
    # ceiling 8000 * 0.75 = 6000; excess 0
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(6000.0)


def test_full_ceiling_is_capacity():
    batteries = (_battery(5000.0, 100.0, 100.0),)
    # ceiling 5000 * 1.00 = 5000; excess 0
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(5000.0)


def test_two_batteries_both_below_ceiling():
    batteries = (_battery(10000.0, 20.0, 90.0), _battery(5000.0, 40.0, 80.0))
    # ceilings 9000 + 4000 = 13000; no excess
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(13000.0)


def test_excess_of_one_battery_is_not_offset_by_room_in_another():
    batteries = (_battery(10000.0, 100.0, 80.0), _battery(10000.0, 10.0, 80.0))
    # ceilings 8000 + 8000 = 16000; excess (1.00 - 0.80) * 10000 = 2000 and 0 -> 18000
    # (the pool as a whole starts at 11000, well below its ceiling)
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(18000.0)


def test_excess_of_several_batteries_adds_up():
    batteries = (
        _battery(10000.0, 90.0, 80.0),
        _battery(4000.0, 100.0, 50.0),
        _battery(6000.0, 30.0, 70.0),
    )
    # ceilings 8000 + 2000 + 4200 = 14200
    # excess 1000 + 2000 + 0 = 3000 -> 17200
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(17200.0)


def test_order_of_batteries_does_not_matter():
    first = _battery(10000.0, 90.0, 80.0)
    second = _battery(4000.0, 20.0, 50.0)
    pool = _pool((first, second))
    # ceilings 8000 + 2000 = 10000; excess 1000 -> 11000
    assert highest_soc_wh(pool, (first, second)) == pytest.approx(11000.0)
    assert highest_soc_wh(pool, (second, first)) == pytest.approx(11000.0)


def test_minimum_soc_does_not_change_result():
    batteries = (_battery(10000.0, 90.0, 80.0, min_soc_pct=20.0),)
    # ceiling 8000 + excess 1000 = 9000; the floor is not subtracted
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(9000.0)


def test_efficiencies_do_not_change_stored_energy():
    batteries = (
        _battery(10000.0, 90.0, 80.0, charging_efficiency=0.5, discharging_efficiency=0.6),
    )
    # stored energy: ceiling 8000 + excess 1000 = 9000
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(9000.0)


def test_vehicle_and_house_battery():
    batteries = (
        _battery(10000.0, 50.0, 90.0, min_soc_pct=10.0),
        _battery(60000.0, 85.0, 80.0, is_vehicle=True, max_discharge_power_w=0.0),
    )
    # ceilings 9000 + 48000 = 57000; excess (0.85 - 0.80) * 60000 = 3000 -> 60000
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(60000.0)


@pytest.mark.parametrize("initial_soc_pct", np.arange(0.0, 101.0, 10.0).tolist())
def test_result_over_range_of_initial_soc(initial_soc_pct):
    batteries = (_battery(10000.0, initial_soc_pct, 60.0),)
    # ceiling 6000 + max(0, initial - 60) % of 10000 Wh = 100 Wh per percent above 60
    expected = 6000.0 + max(0.0, initial_soc_pct - 60.0) * 100.0
    assert highest_soc_wh(_pool(batteries), batteries) == pytest.approx(expected)
