import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile

# The curve class's constructor and query interface are not part of the given outline.
# StubCurve therefore answers a call of any method name (or of the object itself).
# These tests cover how BatteryProfile uses its curve, not the curve's own
# interpolation or range handling. They assume that the profile queries the curve
# by calling it, rather than by reading its data arrays.


class StubCurve:
    def __init__(self, table):
        self.table = table
        self.queries = []

    def _lookup(self, *args, **kwargs):
        c_rate = args[0] if args else next(iter(kwargs.values()))
        self.queries.append(c_rate)
        # None stands for "rejected" or "not a breakpoint"
        return self.table.get(float(c_rate))

    def __call__(self, *args, **kwargs):
        return self._lookup(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._lookup


def make_profile(charge_curve, discharge_curve):
    return BatteryProfile(
        battery_model="test-model",
        chemistry="LFP",
        nominal_voltage_v=51.2,
        max_charge_power_w=5000.0,
        max_discharge_power_w=5000.0,
        technical_min_soc_percent=5.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=charge_curve,
        discharge_efficiency=discharge_curve,
        limit_unit="C",
        charge_map=object(),
        discharge_map=object(),
    )


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.1, 0.91),  # charge table entry at 0.1 C
        (0.5, 0.96),  # charge table entry at 0.5 C
        (1.0, 0.93),  # charge table entry at 1.0 C
    ],
)
def test_returns_charge_curve_value(c_rate, expected):
    charge = StubCurve({0.1: 0.91, 0.5: 0.96, 1.0: 0.93})
    discharge = StubCurve({0.1: 0.81, 0.5: 0.86, 1.0: 0.83})
    profile = make_profile(charge, discharge)

    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


def test_queries_charge_curve_with_given_c_rate_only():
    charge = StubCurve({0.25: 0.94})
    discharge = StubCurve({0.25: 0.84})
    profile = make_profile(charge, discharge)

    profile.charge_efficiency_at(0.25)

    assert charge.queries
    assert np.allclose(charge.queries, 0.25)  # default: no curve scaling, so 0.25 C stays 0.25 C
    assert discharge.queries == []


def test_returns_none_when_curve_gives_no_value():
    charge = StubCurve({0.5: 0.96})
    discharge = StubCurve({2.0: 0.80})
    profile = make_profile(charge, discharge)

    # 2.0 C has no charge value, and the discharge value must not stand in for it
    assert profile.charge_efficiency_at(2.0) is None


def test_repeated_queries_follow_the_requested_c_rate():
    charge = StubCurve({0.2: 0.92, 0.8: 0.95})
    profile = make_profile(charge, StubCurve({}))

    assert profile.charge_efficiency_at(0.2) == pytest.approx(0.92)  # entry at 0.2 C
    assert profile.charge_efficiency_at(0.8) == pytest.approx(0.95)  # entry at 0.8 C
    assert profile.charge_efficiency_at(0.2) == pytest.approx(0.92)  # entry at 0.2 C again


# LOOKS WRONG: the Attributes list omits efficiency_reference_capacity_wh and scale_efficiency_curves, I would expect both to be documented, because their names suggest they can change the efficiency returned.
# NOT SETTLED: scaling of efficiency curves, when scale_efficiency_curves is True, is c_rate converted using nominal_capacity_wh and efficiency_reference_capacity_wh before lookup, and in which direction?
# NOT SETTLED: unit of the returned efficiency, is it a fraction from 0 to 1 or a percentage?
