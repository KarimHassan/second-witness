# The documentation says only that this method returns the precomputed discharge
# limit, or None when discharging is inhibited. It does not describe how to build a
# limit map, so these tests replace both maps with recording stand-ins.
# Assumption: the method gets its answer by calling something on `discharge_map`,
# and that call yields the limit (or None).
# These tests check delegation only. They do not check the numbers in any real map,
# or that a real map inhibits discharge at the right operating points.

import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile


class RecordingMap:
    """Answer any method call, or a direct call, with a fixed value and record it."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def _answer(self, name, args, kwargs):
        self.calls.append((name, args, tuple(sorted(kwargs.items()))))
        return self.result

    def __call__(self, *args, **kwargs):
        return self._answer("__call__", args, kwargs)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self._answer(name, args, kwargs)


def make_profile(discharge_map, charge_map=None):
    return BatteryProfile(
        battery_model="test-pack",
        chemistry="LFP",
        nominal_voltage_v=51.2,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=RecordingMap(0.95),
        discharge_efficiency=RecordingMap(0.95),
        limit_unit="C",
        charge_map=charge_map if charge_map is not None else RecordingMap(9.0),
        discharge_map=discharge_map,
    )


@pytest.mark.parametrize("limit", [0.2, 0.75, 1.0, 2.5])
def test_returns_precomputed_discharge_limit_unchanged(limit):
    profile = make_profile(RecordingMap(limit))
    # expected = the precomputed value itself; no scaling is documented
    assert np.isclose(profile.max_discharge_crate(25.0, 50.0), limit)


def test_returns_none_when_discharge_is_inhibited():
    profile = make_profile(RecordingMap(None))
    # inhibited operating point -> None, not 0.0 or NaN
    assert profile.max_discharge_crate(-30.0, 5.0) is None


def test_uses_discharge_map_and_not_charge_map():
    discharge_map = RecordingMap(0.5)
    charge_map = RecordingMap(3.0)
    profile = make_profile(discharge_map, charge_map)
    # expected = 0.5 (discharge), not 3.0 (charge)
    assert np.isclose(profile.max_discharge_crate(25.0, 50.0), 0.5)
    assert discharge_map.calls
    assert not charge_map.calls


def test_inhibited_discharge_does_not_fall_back_to_charge_limit():
    profile = make_profile(RecordingMap(None), RecordingMap(3.0))
    # discharge inhibited -> None, whatever charging allows
    assert profile.max_discharge_crate(25.0, 50.0) is None


@pytest.mark.parametrize(
    "first, second",
    [
        ((5.0, 50.0), (35.0, 50.0)),  # only temperature differs
        ((25.0, 20.0), (25.0, 80.0)),  # only state of charge differs
    ],
)
def test_map_query_depends_on_each_operating_point_input(first, second):
    # The limit is "at the given operating point", so both inputs must reach the
    # map. This holds for any argument order or unit conversion.
    first_map = RecordingMap(1.0)
    second_map = RecordingMap(1.0)
    make_profile(first_map).max_discharge_crate(*first)
    make_profile(second_map).max_discharge_crate(*second)
    assert first_map.calls != second_map.calls


# LOOKS WRONG: the name `max_discharge_crate` says a C-rate is returned, but `limit_unit` says limit accessors may return another unit; I would expect one fixed unit or a unit-neutral name.

# NOT SETTLED: technical SOC limits and `max_discharge_power_w`: are they already built into the precomputed map, or must this method apply them itself?
