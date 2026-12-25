import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile


class StubLimitMap:
    """Stand-in for a precomputed limit map.

    The map's query interface is not documented, so this stub answers any
    method name, a direct call, or indexing. It assumes only that the map is
    queried with the temperature and the SOC.
    """

    def __init__(self, lookup):
        self._lookup = lookup
        self.queries = []

    def _query(self, *args, **kwargs):
        values = list(args) + list(kwargs.values())
        if len(values) == 1 and isinstance(values[0], tuple):
            values = list(values[0])
        self.queries.append(values)
        return self._lookup(values)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._query

    def __call__(self, *args, **kwargs):
        return self._query(*args, **kwargs)

    def __getitem__(self, key):
        return self._query(key)


def make_profile(discharge_lookup, charge_lookup=lambda values: 9.0):
    charge_map = StubLimitMap(charge_lookup)
    discharge_map = StubLimitMap(discharge_lookup)
    profile = BatteryProfile(
        battery_model="test-pack",
        chemistry="LFP",
        nominal_voltage_v=51.2,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=5.0,
        technical_max_soc_percent=95.0,
        charge_efficiency=None,
        discharge_efficiency=None,
        limit_unit="C",
        charge_map=charge_map,
        discharge_map=discharge_map,
    )
    return profile, charge_map, discharge_map


@pytest.mark.parametrize("limit", [0.25, 0.5, 1.0, 2.0])
def test_returns_precomputed_discharge_limit(limit):
    profile, _, _ = make_profile(lambda values: limit)
    result = profile.max_discharge_crate(25.0, 60.0)
    # documented: the precomputed limit itself, so expected = limit
    assert result == pytest.approx(limit)


def test_returns_none_when_discharge_inhibited():
    profile, _, _ = make_profile(lambda values: None)
    # documented: inhibited operating point gives None
    assert profile.max_discharge_crate(-30.0, 50.0) is None


def test_queries_discharge_map_at_given_operating_point():
    profile, _, discharge_map = make_profile(lambda values: 0.8)
    profile.max_discharge_crate(17.0, 63.0)
    assert discharge_map.queries
    # the operating point is (17 degC, 63 %); argument order of the map is not assumed
    assert any(
        len(query) >= 2 and 17.0 in query and 63.0 in query
        for query in discharge_map.queries
    )


def test_uses_discharge_map_not_charge_map():
    profile, charge_map, _ = make_profile(
        lambda values: 0.7, charge_lookup=lambda values: 0.2
    )
    result = profile.max_discharge_crate(25.0, 50.0)
    # discharge map holds 0.7, charge map holds 0.2; expected = 0.7
    assert result == pytest.approx(0.7)
    assert charge_map.queries == []


def test_result_follows_operating_point():
    table = {
        frozenset({10.0, 40.0}): 0.4,
        frozenset({30.0, 80.0}): 1.2,
    }
    profile, _, _ = make_profile(lambda values: table[frozenset(values[:2])])
    # entry (10 degC, 40 %) = 0.4
    assert profile.max_discharge_crate(10.0, 40.0) == pytest.approx(0.4)
    # entry (30 degC, 80 %) = 1.2
    assert profile.max_discharge_crate(30.0, 80.0) == pytest.approx(1.2)
    # repeating the first query gives 0.4 again
    assert profile.max_discharge_crate(10.0, 40.0) == pytest.approx(0.4)


def test_numpy_scalar_inputs():
    profile, _, _ = make_profile(lambda values: 0.6)
    result = profile.max_discharge_crate(np.float64(25.0), np.float64(50.0))
    # precomputed value 0.6 is returned unchanged
    assert result == pytest.approx(0.6)


# LOOKS WRONG: the method is named max_discharge_crate, but limit_unit says the limit accessors have a configurable unit; I would expect either a guaranteed C-rate or a unit-neutral name, since a caller may read a value in another unit as a C-rate.
# NOT SETTLED: max_discharge_power_w is an "absolute model discharge-power limit"; should max_discharge_crate cap the precomputed limit with it (and if so, converted using which capacity), or does the caller apply it?
# NOT SETTLED: technical_min_soc_percent is a lower SOC limit; must this method return None below it regardless of the map, or is that left to the map or the caller?
