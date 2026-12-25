import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import StorageParams, highest_soc_wh


def make_storage(capacity, ceiling, initial):
    """Build StorageParams from energies in Wh, matching its fields by name."""
    kwargs = {}
    for name, param in inspect.signature(StorageParams).parameters.items():
        n = name.lower()
        is_energy = "soc" in n or "energy" in n
        if "eff" in n:
            value = 1.0
        elif "power" in n:
            value = 5000.0
        elif ("max" in n or "ceil" in n) and is_energy:
            value = ceiling
        elif ("min" in n or "floor" in n) and is_energy:
            value = 0.0
        elif "capacity" in n:
            kwargs[name] = capacity
            continue
        elif "initial" in n or "start" in n or n.startswith("soc"):
            value = initial
        elif param.default is not inspect.Parameter.empty:
            continue
        elif "name" in n or n.endswith("id"):
            kwargs[name] = "battery"
            continue
        elif "cost" in n or "price" in n or "wear" in n or "loss" in n:
            kwargs[name] = 0.0
            continue
        else:
            pytest.fail(f"Test helper cannot fill StorageParams field {name!r}")

        # Convert to the unit that the field name states (energy in Wh otherwise).
        if "eff" not in n and "power" not in n:
            if "percent" in n or "pct" in n:
                value = 100.0 * value / capacity
            elif "fraction" in n or "factor" in n:
                value = value / capacity
        kwargs[name] = value
    return StorageParams(**kwargs)


def evaluate(*specs):
    """Each spec is (capacity_wh, ceiling_wh, initial_wh). The pool holds the sums."""
    batteries = tuple(make_storage(*spec) for spec in specs)
    pool = make_storage(*(sum(column) for column in zip(*specs)))
    return highest_soc_wh(pool, batteries)


def test_single_battery_below_ceiling_returns_ceiling():
    # ceiling 8000 + max(0, 5000 - 8000) = 8000 + 0 = 8000
    assert evaluate((10000.0, 8000.0, 5000.0)) == pytest.approx(8000.0)


def test_single_battery_above_ceiling_adds_excess():
    # ceiling 8000 + (9500 - 8000) = 8000 + 1500 = 9500
    assert evaluate((10000.0, 8000.0, 9500.0)) == pytest.approx(9500.0)


def test_several_batteries_all_below_ceiling():
    # ceilings 8000 + 4500 = 12500; no battery has excess
    result = evaluate((10000.0, 8000.0, 2000.0), (5000.0, 4500.0, 1000.0))
    assert result == pytest.approx(12500.0)


def test_excess_is_not_netted_against_other_batteries_headroom():
    # ceilings 8000 + 4000 = 12000; excess (9000 - 8000) + 0 = 1000; total 13000
    # (pool initial 10000 is below pool ceiling 12000, but battery 1 is above its own)
    result = evaluate((10000.0, 8000.0, 9000.0), (5000.0, 4000.0, 1000.0))
    assert result == pytest.approx(13000.0)


def test_excess_of_every_battery_is_added():
    # ceilings 8000 + 4000 = 12000; excess 1000 + 500 = 1500; total 13500
    result = evaluate((10000.0, 8000.0, 9000.0), (5000.0, 4000.0, 4500.0))
    assert result == pytest.approx(13500.0)


def test_three_mixed_batteries():
    # ceilings 9000 + 4000 + 1600 = 14600
    # excess (10000 - 9000) + 0 + (1900 - 1600) = 1000 + 0 + 300 = 1300
    # total 14600 + 1300 = 15900
    result = evaluate(
        (10000.0, 9000.0, 10000.0),
        (5000.0, 4000.0, 500.0),
        (2000.0, 1600.0, 1900.0),
    )
    assert result == pytest.approx(15900.0)


def test_order_of_batteries_does_not_matter():
    first = (10000.0, 8000.0, 9000.0)
    second = (5000.0, 4000.0, 1000.0)
    # ceilings 12000 + excess 1000 = 13000 in either order
    assert evaluate(first, second) == pytest.approx(13000.0)
    assert evaluate(second, first) == pytest.approx(13000.0)


def test_result_over_range_of_initial_energy():
    initial = np.linspace(0.0, 10000.0, 11)
    results = [evaluate((10000.0, 8000.0, float(x))) for x in initial]
    # ceiling 8000 + max(0, x - 8000) for x = 0, 1000, ..., 10000
    expected = 8000.0 + np.maximum(0.0, initial - 8000.0)
    np.testing.assert_allclose(results, expected)


def test_result_is_finite_scalar():
    result = evaluate((10000.0, 8000.0, 5000.0))
    # ceiling 8000 + 0 = 8000
    assert np.ndim(result) == 0
    assert np.isfinite(result)
    assert result == pytest.approx(8000.0)
