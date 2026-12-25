# The documentation does not say how to construct PrecomputedEfficiencyCurve or what
# its interface is. These tests therefore use a stand-in curve that gives the same
# answer whichever method name is used to query it. This assumes the profile gets the
# efficiency by calling the curve with the C-rate.
# The tests cover only how BatteryProfile passes the query and result through.
# They do NOT verify interpolation, breakpoint handling or out-of-range rejection
# of a real curve.

import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import BatteryProfile


class StandInCurve:
    """Answers from a table; returns None for any C-rate not in the table."""

    def __init__(self, table):
        self.table = table

    def _answer(self, c_rate, *args, **kwargs):
        for point, efficiency in self.table.items():
            if c_rate == pytest.approx(point):
                return efficiency
        return None

    def __call__(self, c_rate, *args, **kwargs):
        return self._answer(c_rate)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._answer


def make_profile(charge_table, discharge_table=None):
    return BatteryProfile(
        battery_model="test-battery",
        chemistry=None,
        nominal_voltage_v=None,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=StandInCurve(charge_table),
        discharge_efficiency=StandInCurve(discharge_table or {}),
        limit_unit="C",
        charge_map=object(),
        discharge_map=object(),
    )


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.1, 0.90),  # table entry at 0.1 C, no arithmetic
        (0.5, 0.95),  # table entry at 0.5 C, no arithmetic
        (1.0, 0.92),  # table entry at 1.0 C, no arithmetic
    ],
)
def test_returns_charge_curve_value_at_given_c_rate(c_rate, expected):
    profile = make_profile({0.1: 0.90, 0.5: 0.95, 1.0: 0.92})

    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


def test_uses_charge_curve_and_not_discharge_curve():
    profile = make_profile({0.5: 0.95}, discharge_table={0.5: 0.80})

    # charge table at 0.5 C is 0.95; the discharge value 0.80 must not appear
    assert profile.charge_efficiency_at(0.5) == pytest.approx(0.95)


def test_returns_none_when_curve_gives_no_value():
    profile = make_profile({0.5: 0.95}, discharge_table={2.0: 0.80})

    # 2.0 C is absent from the charge table, so the expected result is None
    assert profile.charge_efficiency_at(2.0) is None


def test_repeated_queries_are_independent():
    profile = make_profile({0.2: 0.91, 0.8: 0.94})

    assert profile.charge_efficiency_at(0.2) == pytest.approx(0.91)  # entry at 0.2 C
    assert profile.charge_efficiency_at(0.8) == pytest.approx(0.94)  # entry at 0.8 C
    assert profile.charge_efficiency_at(0.2) == pytest.approx(0.91)  # entry at 0.2 C again


# LOOKS WRONG: max_charge_crate and max_discharge_crate are named as C-rates, I would expect a unit-neutral name or a fixed C-rate unit, because limit_unit says the limit accessors' unit can vary.
# NOT SETTLED: efficiency_reference_capacity_wh and scale_efficiency_curves are undocumented: when scaling is enabled, how should c_rate be converted before the curve lookup?
# NOT SETTLED: the unit of the returned efficiency is unstated: is it a fraction from 0 to 1 or a percentage from 0 to 100?
