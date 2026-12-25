# SCOPE OF THIS EVIDENCE: the constructor and query interface of PrecomputedEfficiencyCurve
# were not supplied, so a stand-in curve is used. These tests assume that
# charge_efficiency_at queries the curve by calling it, or one of its methods, with the C-rate.
# They check the delegation done by BatteryProfile only. They do NOT verify the real curve's
# interpolation, breakpoint lookup or out-of-range rejection.

import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile


class StandInCurve:
    """Answers any query with a known function of the C-rate and records the C-rate."""

    def __init__(self, function):
        self.function = function
        self.queried = []

    def __call__(self, *args, **kwargs):
        c_rate = args[0] if args else next(iter(kwargs.values()))
        self.queried.append(c_rate)
        return self.function(c_rate)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self.__call__


def charge_line(c_rate):
    return 0.98 - 0.10 * c_rate


def discharge_line(c_rate):
    return 0.90 - 0.20 * c_rate


def make_profile(charge_curve, discharge_curve, **overrides):
    values = dict(
        battery_model="test-model",
        chemistry="LFP",
        nominal_voltage_v=51.2,
        max_charge_power_w=5000.0,
        max_discharge_power_w=5000.0,
        technical_min_soc_percent=5.0,
        technical_max_soc_percent=95.0,
        charge_efficiency=charge_curve,
        discharge_efficiency=discharge_curve,
        limit_unit="C",
        charge_map=object(),  # not relevant to efficiency queries
        discharge_map=object(),  # not relevant to efficiency queries
    )
    values.update(overrides)
    return BatteryProfile(**values)


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.25, 0.955),  # 0.98 - 0.10 * 0.25 = 0.955
        (0.5, 0.93),  # 0.98 - 0.10 * 0.5 = 0.93
        (1.0, 0.88),  # 0.98 - 0.10 * 1.0 = 0.88
    ],
)
def test_returns_value_of_charge_curve(c_rate, expected):
    profile = make_profile(StandInCurve(charge_line), StandInCurve(discharge_line))

    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


def test_queries_charge_curve_with_unchanged_c_rate():
    charge = StandInCurve(charge_line)
    profile = make_profile(charge, StandInCurve(discharge_line))

    profile.charge_efficiency_at(0.37)

    assert charge.queried
    np.testing.assert_allclose(charge.queried, 0.37)  # absolute C-rate given by the caller


def test_does_not_query_discharge_curve():
    discharge = StandInCurve(discharge_line)
    profile = make_profile(StandInCurve(charge_line), discharge)

    profile.charge_efficiency_at(0.5)

    assert discharge.queried == []


def test_returns_none_when_curve_has_no_value():
    # Covers propagation of the curve's "rejected / not a breakpoint" answer.
    profile = make_profile(StandInCurve(lambda c_rate: None), StandInCurve(discharge_line))

    assert profile.charge_efficiency_at(3.0) is None


def test_capacity_fields_do_not_change_c_rate_when_scaling_is_disabled():
    charge = StandInCurve(charge_line)
    profile = make_profile(
        charge,
        StandInCurve(discharge_line),
        nominal_capacity_wh=10000.0,
        efficiency_reference_capacity_wh=5000,
        scale_efficiency_curves=False,
    )

    # No scaling: 0.98 - 0.10 * 0.5 = 0.93
    assert profile.charge_efficiency_at(0.5) == pytest.approx(0.93)
    np.testing.assert_allclose(charge.queried, 0.5)


# LOOKS WRONG: the Attributes list omits efficiency_reference_capacity_wh and scale_efficiency_curves, I would expect both to be documented, because their names indicate they can affect efficiency queries.
# NOT SETTLED: effect of scale_efficiency_curves=True, how should efficiency_reference_capacity_wh and nominal_capacity_wh change the queried C-rate or the returned efficiency?
