import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization import terminalvalue
from akkudoktoreos.optimization.terminalvalue import highest_soc_wh

# ASSUMPTION: the documentation does not give the fields of StorageParams.
# The helper below assumes StorageParams is reachable from the terminalvalue module
# and tries common field names. If none match, it fails with a message saying so.
# Such a failure is a problem in this test setup, not evidence about highest_soc_wh.

CAPACITY_WH = 20000.0

# Field name -> the quantity it receives.
FIELD_NAMES = {
    "capacity_wh": "capacity",
    "max_soc_wh": "ceiling",
    "soc_max_wh": "ceiling",
    "max_wh": "ceiling",
    "initial_soc_wh": "start",
    "soc_initial_wh": "start",
    "start_soc_wh": "start",
    "soc_wh": "start",
    "min_soc_wh": "floor",
    "soc_min_wh": "floor",
    "max_soc_percentage": "ceiling_percent",
    "initial_soc_percentage": "start_percent",
    "min_soc_percentage": "floor",
    "charging_efficiency": "efficiency",
    "discharging_efficiency": "efficiency",
    "charge_efficiency": "efficiency",
    "discharge_efficiency": "efficiency",
    "max_charge_power_w": "power",
    "max_discharge_power_w": "power",
}


def storage(ceiling_wh, start_wh):
    cls = getattr(terminalvalue, "StorageParams", None)
    if cls is None:
        pytest.fail("Test setup: StorageParams is not available from terminalvalue")

    values = {
        "capacity": CAPACITY_WH,
        "ceiling": float(ceiling_wh),
        "start": float(start_wh),
        "floor": 0.0,
        "ceiling_percent": 100.0 * ceiling_wh / CAPACITY_WH,
        "start_percent": 100.0 * start_wh / CAPACITY_WH,
        "efficiency": 1.0,
        "power": 5000.0,
    }
    kwargs = {}
    supplied = set()
    for name, parameter in inspect.signature(cls).parameters.items():
        if name in FIELD_NAMES:
            kwargs[name] = values[FIELD_NAMES[name]]
            supplied.add(FIELD_NAMES[name])
        elif parameter.default is inspect.Parameter.empty:
            pytest.fail(f"Test setup: unknown required StorageParams field {name!r}")

    if not supplied & {"ceiling", "ceiling_percent"}:
        pytest.fail("Test setup: no operating ceiling field found in StorageParams")
    if not supplied & {"start", "start_percent"}:
        pytest.fail("Test setup: no starting charge field found in StorageParams")
    return cls(**kwargs)


def test_single_battery_below_ceiling_returns_ceiling():
    battery = storage(8000, 3000)
    pool = storage(8000, 3000)
    # ceiling 8000 + max(0, 3000 - 8000) = 8000 + 0 = 8000
    assert highest_soc_wh(pool, (battery,)) == pytest.approx(8000.0)


def test_single_battery_above_ceiling_adds_excess():
    battery = storage(8000, 9500)
    pool = storage(8000, 9500)
    # ceiling 8000 + (9500 - 8000) = 8000 + 1500 = 9500
    assert highest_soc_wh(pool, (battery,)) == pytest.approx(9500.0)


def test_several_batteries_all_below_ceiling():
    batteries = (storage(8000, 2000), storage(4000, 1000))
    pool = storage(12000, 3000)
    # ceiling 8000 + 4000 = 12000; excess 0 + 0; total 12000
    assert highest_soc_wh(pool, batteries) == pytest.approx(12000.0)


def test_excess_is_not_offset_by_headroom_of_another_battery():
    batteries = (storage(8000, 9000), storage(4000, 500))
    pool = storage(12000, 9500)
    # pool ceiling 12000; excess (9000 - 8000) + max(0, 500 - 4000) = 1000 + 0
    # total 12000 + 1000 = 13000, although the pool starts below its ceiling
    assert highest_soc_wh(pool, batteries) == pytest.approx(13000.0)


def test_excess_of_each_battery_is_summed():
    batteries = (storage(8000, 8700), storage(4000, 4300), storage(2000, 100))
    pool = storage(14000, 13100)
    # pool ceiling 8000 + 4000 + 2000 = 14000
    # excess (8700 - 8000) + (4300 - 4000) + 0 = 700 + 300 = 1000
    # total 14000 + 1000 = 15000
    assert highest_soc_wh(pool, batteries) == pytest.approx(15000.0)


def test_battery_order_does_not_matter():
    first = storage(8000, 9000)
    second = storage(4000, 500)
    pool = storage(12000, 9500)
    # either order: 12000 + 1000 + 0 = 13000
    results = [
        highest_soc_wh(pool, (first, second)),
        highest_soc_wh(pool, (second, first)),
    ]
    np.testing.assert_allclose(results, [13000.0, 13000.0])
