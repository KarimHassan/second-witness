# SCOPE OF THIS EVIDENCE: the constructor and interface of PrecomputedEfficiencyCurve
# were not provided, so a stand-in curve is used. These tests assume that
# charge_efficiency_at asks the charge curve about a C-rate with a single argument.
# They check only that forwarding. They do NOT check interpolation, breakpoint
# handling, curve rejection, the documented None cases or efficiency-curve scaling.

import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile


class StubCurve:
    """Table-backed curve which answers a call or any one-argument method."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def _lookup(self, *args, **kwargs):
        values = [*args, *kwargs.values()]
        assert len(values) == 1
        self.calls.append(values[0])
        return self.table[values[0]]

    def __call__(self, *args, **kwargs):
        return self._lookup(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._lookup


def make_profile(charge_curve, discharge_curve):
    return BatteryProfile(
        battery_model="test-battery",
        chemistry=None,
        nominal_voltage_v=None,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=charge_curve,
        discharge_efficiency=discharge_curve,
        limit_unit="C",
        charge_map=None,
        discharge_map=None,
    )


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.1, 0.91),  # charge table entry at 0.1 C
        (0.5, 0.96),  # charge table entry at 0.5 C
        (1.0, 0.93),  # charge table entry at 1.0 C
    ],
)
def test_returns_charge_curve_value_at_c_rate(c_rate, expected):
    charge = StubCurve({0.1: 0.91, 0.5: 0.96, 1.0: 0.93})
    discharge = StubCurve({0.1: 0.81, 0.5: 0.86, 1.0: 0.83})

    result = make_profile(charge, discharge).charge_efficiency_at(c_rate)

    assert result == pytest.approx(expected)


def test_queries_charge_curve_with_unchanged_c_rate_and_not_discharge_curve():
    charge = StubCurve({0.25: 0.95})
    discharge = StubCurve({0.25: 0.85})

    make_profile(charge, discharge).charge_efficiency_at(0.25)

    assert charge.calls == [0.25]  # absolute C-rate, scaling disabled by default
    assert discharge.calls == []


def test_accepts_numpy_float_c_rate():
    charge = StubCurve({0.5: 0.96})
    discharge = StubCurve({0.5: 0.86})

    result = make_profile(charge, discharge).charge_efficiency_at(np.float64(0.5))

    assert result == pytest.approx(0.96)  # charge table entry at 0.5 C


# NOT SETTLED: scale_efficiency_curves and efficiency_reference_capacity_wh are undocumented; when scaling is enabled, how is the given C-rate converted before the curve lookup?
