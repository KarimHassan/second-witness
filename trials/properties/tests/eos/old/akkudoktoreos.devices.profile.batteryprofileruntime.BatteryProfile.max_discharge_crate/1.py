import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile

# The documentation gives no public way to build a limit map with known values.
# These stubs therefore assume that the profile queries its map through a call
# (any method name, or calling the map itself) that returns the limit or None.


class StubLimitMap:
    """Stand-in for a precomputed limit map that returns one configured value."""

    def __init__(self, value):
        self.value = value

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._lookup

    def __call__(self, *args, **kwargs):
        return self._lookup(*args, **kwargs)

    def _lookup(self, *args, **kwargs):
        return self.value


def make_profile(discharge_value, charge_value=7.0):
    return BatteryProfile(
        battery_model="test-model",
        chemistry=None,
        nominal_voltage_v=None,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=object(),
        discharge_efficiency=object(),
        limit_unit="c_rate",
        charge_map=StubLimitMap(charge_value),
        discharge_map=StubLimitMap(discharge_value),
    )


@pytest.mark.parametrize("limit", [0.2, 0.5, 1.0, 2.5])
def test_returns_precomputed_discharge_limit(limit):
    profile = make_profile(discharge_value=limit)

    result = profile.max_discharge_crate(temperature_degC=25.0, soc_percent=50.0)

    # expected = the precomputed discharge value, unchanged: limit -> limit
    assert result == pytest.approx(limit)


@pytest.mark.parametrize(
    "temperature_degC, soc_percent",
    [(-10.0, 20.0), (0.0, 50.0), (25.0, 80.0), (45.0, 95.0)],
)
def test_returns_precomputed_limit_at_various_operating_points(temperature_degC, soc_percent):
    profile = make_profile(discharge_value=0.75)

    result = profile.max_discharge_crate(temperature_degC, soc_percent)

    # the map holds 0.75 at every operating point, so expected = 0.75
    assert result == pytest.approx(0.75)


def test_returns_none_when_discharging_is_inhibited():
    # charge value 7.0 must not be used as a fallback for an inhibited discharge
    profile = make_profile(discharge_value=None, charge_value=7.0)

    result = profile.max_discharge_crate(temperature_degC=25.0, soc_percent=50.0)

    # no discharge limit at this point, so expected = None
    assert result is None


def test_uses_discharge_limit_and_not_charge_limit():
    profile = make_profile(discharge_value=1.5, charge_value=0.3)

    result = profile.max_discharge_crate(temperature_degC=25.0, soc_percent=50.0)

    # discharge value = 1.5, charge value = 0.3, expected = 1.5
    assert result == pytest.approx(1.5)


def test_accepts_numpy_scalar_inputs():
    profile = make_profile(discharge_value=0.8)

    result = profile.max_discharge_crate(np.float64(25.0), np.float64(50.0))

    # expected = the precomputed discharge value 0.8
    assert result == pytest.approx(0.8)


# LOOKS WRONG: the method is named `max_discharge_crate`, but `limit_unit` says it gives the unit of the values returned by the limit accessors; I would expect a fixed C-rate (1/h), or a unit-neutral name, because a configurable unit contradicts "crate".

# NOT SETTLED: a precomputed limit of zero could be returned as 0.0 or as None; should None be the only signal that discharging is inhibited?
# NOT SETTLED: nothing says whether this method itself enforces the technical SOC window; should it return None below `technical_min_soc_percent` even if the map holds a limit there?
