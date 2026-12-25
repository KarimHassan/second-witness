import numpy as np
import pytest

from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.terminalvalue import highest_soc_wh


def _battery(capacity_wh, initial_pct, max_pct, **kwargs):
    return StorageParams(
        capacity_wh=capacity_wh,
        initial_soc_pct=initial_pct,
        max_soc_pct=max_pct,
        **kwargs,
    )


def _pool(batteries):
    """Build a pool whose capacity, ceiling and initial energy are the members' sums."""
    capacity = sum(b.capacity_wh for b in batteries)
    ceiling = sum(b.capacity_wh * b.max_soc_pct / 100 for b in batteries)
    initial = sum(b.capacity_wh * b.initial_soc_pct / 100 for b in batteries)
    return StorageParams(
        capacity_wh=capacity,
        initial_soc_pct=100 * initial / capacity,
        max_soc_pct=100 * ceiling / capacity,
    )


def _check(batteries, expected):
    result = highest_soc_wh(_pool(batteries), batteries)
    assert result == pytest.approx(expected)


def test_single_battery_below_ceiling_returns_ceiling():
    # ceiling 10000 * 0.8 = 8000; initial 5000 is below it, so excess 0
    _check((_battery(10000.0, 50.0, 80.0),), 8000.0)


def test_single_battery_above_ceiling_returns_initial_energy():
    # ceiling 8000; initial 9500; 8000 + (9500 - 8000) = 9500
    _check((_battery(10000.0, 95.0, 80.0),), 9500.0)


def test_single_battery_at_ceiling():
    # ceiling 8000; initial 8000; excess 0
    _check((_battery(10000.0, 80.0, 80.0),), 8000.0)


def test_full_ceiling_is_capacity():
    # 6000 * 1.0 = 6000
    _check((_battery(6000.0, 20.0, 100.0),), 6000.0)


def test_two_batteries_below_their_ceilings():
    # 10000 * 0.9 + 5000 * 0.6 = 9000 + 3000 = 12000
    batteries = (_battery(10000.0, 10.0, 90.0), _battery(5000.0, 30.0, 60.0))
    _check(batteries, 12000.0)


def test_excess_of_one_is_not_offset_by_headroom_of_another():
    # ceilings 5000 + 8000 = 13000
    # first holds 9000, excess 4000; second holds 1000, excess 0
    # 13000 + 4000 = 17000 (pooled initial 10000 is below the pooled ceiling)
    batteries = (_battery(10000.0, 90.0, 50.0), _battery(10000.0, 10.0, 80.0))
    _check(batteries, 17000.0)


def test_both_batteries_above_their_ceilings():
    # ceilings 8000 * 0.5 + 4000 * 0.75 = 4000 + 3000 = 7000
    # excess (6000 - 4000) + (4000 - 3000) = 3000; total 10000
    batteries = (_battery(8000.0, 75.0, 50.0), _battery(4000.0, 100.0, 75.0))
    _check(batteries, 10000.0)


def test_house_battery_and_vehicle():
    # house: ceiling 10000 * 0.9 = 9000, holds 2000, excess 0
    # vehicle: ceiling 60000 * 0.8 = 48000, holds 54000, excess 6000
    # 9000 + 48000 + 6000 = 63000
    batteries = (
        _battery(10000.0, 20.0, 90.0),
        _battery(60000.0, 90.0, 80.0, is_vehicle=True, max_discharge_power_w=0.0),
    )
    _check(batteries, 63000.0)


def test_floor_and_efficiencies_do_not_change_stored_energy():
    # ceiling 10000 * 0.8 = 8000; initial 3000 is below it
    battery = _battery(
        10000.0,
        30.0,
        80.0,
        min_soc_pct=20.0,
        charging_efficiency=0.5,
        discharging_efficiency=0.6,
    )
    _check((battery,), 8000.0)


def test_random_fleets_match_sum_of_larger_of_ceiling_and_initial():
    rng = np.random.default_rng(12345)
    for _ in range(100):
        count = int(rng.integers(1, 5))
        capacity = rng.uniform(1000.0, 80000.0, count)
        initial = rng.uniform(0.0, 100.0, count)
        maximum = rng.uniform(10.0, 100.0, count)
        batteries = tuple(
            _battery(float(c), float(i), float(m))
            for c, i, m in zip(capacity, initial, maximum)
        )
        # per battery: ceiling + max(initial - ceiling, 0) = capacity * max(initial, max) / 100
        expected = float(np.sum(capacity * np.maximum(initial, maximum) / 100))
        _check(batteries, expected)
