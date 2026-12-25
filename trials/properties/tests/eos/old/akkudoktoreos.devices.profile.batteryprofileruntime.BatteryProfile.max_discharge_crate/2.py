"""Tests for BatteryProfile.max_discharge_crate.

The documentation says the method returns the precomputed discharge limit for the
operating point, or None if discharging is inhibited, and that the precomputed
maps answer queries at runtime. The map's query interface is not documented, so
a stand-in map answers any method call (or a direct call) with a chosen value.

These tests cover the method's delegation only. They do not check the numbers in
any real battery's limit map. An implementation that reads raw data from the map
instead of calling it would need a different stand-in.
"""

import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile


class StubMap:
    """Limit map or curve that gives the same answer to every query."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def _query(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.answer

    def __call__(self, *args, **kwargs):
        return self._query(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._query


def make_profile(discharge_map, charge_map=None):
    return BatteryProfile(
        battery_model="test-battery",
        chemistry="LFP",
        nominal_voltage_v=51.2,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=StubMap(0.95),
        discharge_efficiency=StubMap(0.94),
        limit_unit="C",
        charge_map=charge_map if charge_map is not None else StubMap(0.25),
        discharge_map=discharge_map,
        nominal_capacity_wh=10000.0,
    )


@pytest.mark.parametrize("limit", [0.2, 0.5, 1.0, 2.0])
def test_returns_precomputed_discharge_limit(limit):
    profile = make_profile(StubMap(limit))

    result = profile.max_discharge_crate(25.0, 50.0)

    # expected = the precomputed value itself; no power cap is configured
    assert result == pytest.approx(limit)


def test_returns_none_when_discharge_is_inhibited():
    profile = make_profile(StubMap(None), charge_map=StubMap(0.5))

    result = profile.max_discharge_crate(-20.0, 50.0)

    # expected = None: the discharge map has no permitted limit here
    assert result is None


def test_uses_discharge_map_and_not_charge_map():
    discharge_map = StubMap(0.8)
    charge_map = StubMap(0.3)
    profile = make_profile(discharge_map, charge_map=charge_map)

    result = profile.max_discharge_crate(25.0, 50.0)

    # expected = 0.8 (discharge value), not 0.3 (charge value)
    assert result == pytest.approx(0.8)
    assert discharge_map.calls
    assert not charge_map.calls


@pytest.mark.parametrize(
    "other_point",
    [
        (5.0, 67.0),  # only the temperature differs
        (23.5, 31.0),  # only the state of charge differs
    ],
)
def test_query_depends_on_operating_point(other_point):
    first_map = StubMap(0.7)
    second_map = StubMap(0.7)

    make_profile(first_map).max_discharge_crate(23.5, 67.0)
    make_profile(second_map).max_discharge_crate(*other_point)

    # expected: a different operating point produces a different map query
    assert first_map.calls
    assert second_map.calls
    assert repr(first_map.calls) != repr(second_map.calls)


def test_accepts_numpy_scalar_inputs():
    profile = make_profile(StubMap(0.6))

    result = profile.max_discharge_crate(np.float64(25.0), np.float64(50.0))

    # expected = 0.6, the precomputed value
    assert result == pytest.approx(0.6)


def test_repeated_query_returns_same_limit():
    profile = make_profile(StubMap(0.4))

    first = profile.max_discharge_crate(20.0, 80.0)
    second = profile.max_discharge_crate(20.0, 80.0)

    # expected = 0.4 both times: the map is precomputed and the profile is frozen
    assert first == pytest.approx(0.4)
    assert second == pytest.approx(0.4)


# LOOKS WRONG: the method is named `max_discharge_crate` (a C-rate, 1/h), but `limit_unit` says the unit of limit accessor values varies per profile; I would expect a fixed C-rate or a unit-neutral name, or a caller may read another unit as a C-rate.

# NOT SETTLED: `max_discharge_power_w` is an absolute model limit; should this method cap its result by it (converted using which capacity and unit), or is the caller responsible?
# NOT SETTLED: below `technical_min_soc_percent`, must this method return None itself, or is that guaranteed by the precomputed map or left to the caller?
