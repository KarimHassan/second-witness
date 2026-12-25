"""Tests for highest_soc_wh, derived from its documentation only.

Expected value:
    pool ceiling + sum over batteries of max(0, start_i - ceiling_i)

ASSUMPTION: the fields of StorageParams were not given. make_storage() maps
them by name and fails with an explicit "test setup" message if it cannot.
Such a failure says nothing about highest_soc_wh itself.
"""

import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import StorageParams, highest_soc_wh


def make_storage(capacity, ceiling, start, floor=0.0):
    """Build a StorageParams from energies given in Wh."""
    kwargs = {}
    mapped = set()

    for name, param in inspect.signature(StorageParams).parameters.items():
        key = name.lower()

        def scaled(value_wh):
            if "percent" in key or "pct" in key:
                return 100.0 * value_wh / capacity
            if "fraction" in key or "factor" in key:
                return value_wh / capacity
            return float(value_wh)

        if "eff" in key:
            kwargs[name] = 1.0
        elif "power" in key or key.endswith("_w"):
            kwargs[name] = 1.0e6
        elif any(t in key for t in ("max_soc", "soc_max", "ceil", "max_energy", "energy_max", "upper")):
            kwargs[name] = scaled(ceiling)
            mapped.add("ceiling")
        elif any(t in key for t in ("min_soc", "soc_min", "floor", "min_energy", "energy_min", "lower")):
            kwargs[name] = scaled(floor)
        elif any(t in key for t in ("initial", "start", "current")) or key in ("soc_wh", "energy_wh", "soc"):
            kwargs[name] = scaled(start)
            mapped.add("start")
        elif "capacity" in key:
            kwargs[name] = float(capacity)
        elif key in ("name", "device_id", "id"):
            kwargs[name] = "battery"
        elif param.default is inspect.Parameter.empty:
            pytest.fail(f"test setup: unknown required StorageParams field {name!r}")

    if mapped != {"ceiling", "start"}:
        pytest.fail(f"test setup: could not map ceiling and start fields, mapped {mapped}")

    return StorageParams(**kwargs)


def make_system(*specs):
    """Build (pool, batteries) from (capacity, ceiling, start) tuples in Wh."""
    batteries = tuple(make_storage(*spec) for spec in specs)
    capacity, ceiling, start = (sum(column) for column in zip(*specs))
    pool = make_storage(capacity, ceiling, start)
    return pool, batteries


def test_single_battery_below_ceiling_returns_ceiling():
    pool, batteries = make_system((10_000, 8_000, 3_000))
    # 8000 + max(0, 3000 - 8000) = 8000
    assert highest_soc_wh(pool, batteries) == pytest.approx(8_000)


def test_single_battery_above_ceiling_adds_excess():
    pool, batteries = make_system((10_000, 8_000, 9_500))
    # 8000 + (9500 - 8000) = 9500
    assert highest_soc_wh(pool, batteries) == pytest.approx(9_500)


def test_single_battery_starting_at_ceiling():
    pool, batteries = make_system((10_000, 8_000, 8_000))
    # 8000 + 0 = 8000
    assert highest_soc_wh(pool, batteries) == pytest.approx(8_000)


def test_two_batteries_both_below_ceiling():
    pool, batteries = make_system((10_000, 9_000, 2_000), (5_000, 4_000, 1_000))
    # (9000 + 4000) + 0 + 0 = 13000
    assert highest_soc_wh(pool, batteries) == pytest.approx(13_000)


def test_excess_is_not_netted_against_other_battery_headroom():
    pool, batteries = make_system((10_000, 8_000, 10_000), (10_000, 8_000, 1_000))
    # (8000 + 8000) + (10000 - 8000) + 0 = 18000
    # pool start is 11000, below the pool ceiling of 16000
    assert highest_soc_wh(pool, batteries) == pytest.approx(18_000)


def test_two_batteries_both_above_ceiling():
    pool, batteries = make_system((10_000, 8_000, 9_000), (5_000, 3_000, 4_500))
    # (8000 + 3000) + 1000 + 1500 = 13500
    assert highest_soc_wh(pool, batteries) == pytest.approx(13_500)


def test_three_batteries_mixed():
    pool, batteries = make_system(
        (10_000, 8_000, 8_500),
        (6_000, 5_000, 2_000),
        (4_000, 2_000, 4_000),
    )
    # (8000 + 5000 + 2000) + 500 + 0 + 2000 = 17500
    assert highest_soc_wh(pool, batteries) == pytest.approx(17_500)


def test_battery_order_does_not_matter():
    specs = ((10_000, 8_000, 9_000), (6_000, 5_000, 2_000), (4_000, 2_000, 3_000))
    pool, batteries = make_system(*specs)
    # (8000 + 5000 + 2000) + 1000 + 0 + 1000 = 17000
    assert highest_soc_wh(pool, batteries) == pytest.approx(17_000)
    assert highest_soc_wh(pool, batteries[::-1]) == pytest.approx(17_000)


@pytest.mark.parametrize("start", np.linspace(500.0, 9_500.0, 7).tolist())
def test_result_across_start_levels(start):
    pool, batteries = make_system((10_000, 7_000, start))
    # 7000 + max(0, start - 7000)
    expected = 7_000 + max(0.0, start - 7_000)
    assert highest_soc_wh(pool, batteries) == pytest.approx(expected)
