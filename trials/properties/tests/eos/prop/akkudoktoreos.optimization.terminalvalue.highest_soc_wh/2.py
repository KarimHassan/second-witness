# The documentation does not name the fields of StorageParams. make_storage() maps the
# constructor's parameter names to their meanings and fails loudly on a name it does not
# recognise. Such a failure is a problem with this test setup, not with highest_soc_wh.
import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import StorageParams, highest_soc_wh


def make_storage(capacity, ceiling, initial):
    """Build a StorageParams from capacity, operating ceiling and starting energy [Wh]."""
    known = {
        "device_id": "battery",
        "name": "battery",
        "capacity_wh": float(capacity),
        "min_soc_wh": 0.0,
        "min_soc_percentage": 0,
        "min_soc_factor": 0.0,
        "min_soc_fraction": 0.0,
        "max_soc_wh": float(ceiling),
        "max_soc_percentage": 100.0 * ceiling / capacity,
        "max_soc_factor": ceiling / capacity,
        "max_soc_fraction": ceiling / capacity,
        "initial_soc_wh": float(initial),
        "start_soc_wh": float(initial),
        "soc_wh": float(initial),
        "initial_soc_percentage": 100.0 * initial / capacity,
        "initial_soc_factor": initial / capacity,
        "initial_soc_fraction": initial / capacity,
        "charging_efficiency": 1.0,
        "discharging_efficiency": 1.0,
        "charge_efficiency": 1.0,
        "discharge_efficiency": 1.0,
        "max_charge_power_w": 5000.0,
        "max_discharge_power_w": 5000.0,
        "max_charge_w": 5000.0,
        "max_discharge_w": 5000.0,
        "levelized_cost_of_storage_kwh": 0.0,
    }
    parameters = inspect.signature(StorageParams).parameters
    ceiling_names = {n for n in known if n.startswith("max_soc_")}
    initial_names = {n for n in known if n.startswith(("initial_soc_", "start_soc_"))} | {"soc_wh"}
    if not (ceiling_names & set(parameters)) or not (initial_names & set(parameters)):
        pytest.fail(f"Test setup: unrecognised StorageParams fields {list(parameters)}")

    kwargs = {}
    for name, parameter in parameters.items():
        if name in known:
            kwargs[name] = known[name]
        elif parameter.default is inspect.Parameter.empty:
            pytest.fail(f"Test setup: no value for required StorageParams field {name!r}")
    return StorageParams(**kwargs)


def make_system(*specs):
    """Return (pool, batteries) from (capacity, ceiling, initial) triples."""
    batteries = tuple(make_storage(*spec) for spec in specs)
    # The pool's capacity, ceiling and starting energy are the sums over its batteries.
    pool = make_storage(*(sum(column) for column in zip(*specs)))
    return pool, batteries


def evaluate(*specs):
    return highest_soc_wh(*make_system(*specs))


def test_single_battery_below_ceiling_returns_ceiling():
    # ceiling 8000 + max(0, 3000 - 8000) = 8000 + 0 = 8000
    assert evaluate((10000, 8000, 3000)) == pytest.approx(8000.0)


def test_single_battery_at_ceiling_returns_ceiling():
    # ceiling 8000 + (8000 - 8000) = 8000
    assert evaluate((10000, 8000, 8000)) == pytest.approx(8000.0)


def test_single_battery_above_ceiling_adds_excess():
    # ceiling 8000 + (9500 - 8000) = 8000 + 1500 = 9500
    assert evaluate((10000, 8000, 9500)) == pytest.approx(9500.0)


def test_two_batteries_both_below_ceiling():
    # ceilings 8000 + 4000 = 12000; no excess
    assert evaluate((10000, 8000, 2000), (5000, 4000, 1000)) == pytest.approx(12000.0)


def test_two_batteries_both_above_ceiling():
    # ceilings 8000 + 4000 = 12000; excess 1000 + 500 = 1500; total 13500
    assert evaluate((10000, 8000, 9000), (5000, 4000, 4500)) == pytest.approx(13500.0)


def test_headroom_of_one_battery_does_not_offset_excess_of_another():
    # ceilings 8000 + 4000 = 12000; excess (9500 - 8000) + 0 = 1500; total 13500
    # The pooled start 10500 is below the pooled ceiling 12000, but the excess still counts.
    assert evaluate((10000, 8000, 9500), (5000, 4000, 1000)) == pytest.approx(13500.0)


def test_three_batteries_mixed():
    # ceilings 8000 + 4000 + 1500 = 13500; excess 0 + 800 + 300 = 1100; total 14600
    result = evaluate((10000, 8000, 5000), (5000, 4000, 4800), (2000, 1500, 1800))
    assert result == pytest.approx(14600.0)


def test_battery_order_does_not_matter():
    specs = ((10000, 8000, 9500), (5000, 4000, 1000), (2000, 1500, 1800))
    # ceilings 13500 + excess (1500 + 0 + 300) = 15300
    assert evaluate(*specs) == pytest.approx(15300.0)
    assert evaluate(*specs[::-1]) == pytest.approx(15300.0)


def test_result_follows_starting_energy_only_above_ceiling():
    starts = [0, 4000, 8000, 9000, 10000]
    # 8000 + max(0, start - 8000)
    expected = [8000, 8000, 8000, 9000, 10000]
    results = [evaluate((10000, 8000, start)) for start in starts]
    np.testing.assert_allclose(results, expected)


def test_result_is_finite_scalar():
    result = evaluate((10000, 8000, 9500), (5000, 4000, 1000))
    assert np.ndim(result) == 0
    assert np.isfinite(result)
