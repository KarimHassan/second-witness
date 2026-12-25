import numpy as np
import pytest

from akkudoktoreos.devices.profile.inverterprofile import InverterProfile
from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    PrecomputedCurve,
)

TEMPS = (25.0, 40.0, 60.0)
FRACTIONS = (1.0, 0.9, 0.5)


def make_curve(
    x,
    y,
    interpolation=CurveInterpolation.LINEAR,
    out_of_range=OutOfRangeBehavior.CLAMP_TO_NEAREST,
):
    slopes = tuple((y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1))
    intercepts = tuple(y[i] - slopes[i] * x[i] for i in range(len(x) - 1))
    midpoints = tuple((x[i] + x[i + 1]) / 2 for i in range(len(x) - 1))
    return PrecomputedCurve(
        x=tuple(x),
        y=tuple(y),
        interpolation=interpolation,
        out_of_range_behavior=out_of_range,
        slopes=slopes,
        intercepts=intercepts,
        midpoints=midpoints,
    )


def make_profile(power_derating=None, nominal_power_w=5000.0):
    efficiency = make_curve((0.0, 1.0), (0.9, 0.95))
    return InverterProfile(
        inverter_model="test-inverter",
        nominal_power_w=nominal_power_w,
        max_ac_charge_power_w=None,
        ac_charge_limits_total_charge=False,
        dc_to_ac_efficiency=efficiency,
        ac_to_dc_efficiency=efficiency,
        power_derating=power_derating,
    )


@pytest.mark.parametrize("temperature", [-20.0, 0.0, 25.0, 45.0, 80.0])
def test_without_derating_curve_returns_one(temperature):
    # No derating curve -> 1.0
    assert make_profile().power_fraction_at(temperature) == 1.0


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (25.0, 1.0),  # breakpoint
        (40.0, 0.9),  # breakpoint
        (60.0, 0.5),  # breakpoint
        (31.0, 0.96),  # 1.0 + (31-25)/(40-25) * (0.9-1.0) = 1.0 - 0.4*0.1
        (32.5, 0.95),  # 1.0 + 7.5/15 * (-0.1)
        (50.0, 0.7),  # 0.9 + (50-40)/(60-40) * (0.5-0.9) = 0.9 - 0.5*0.4
        (55.0, 0.6),  # 0.9 + 15/20 * (-0.4)
    ],
)
def test_linear_derating_interpolates_over_temperature(temperature, expected):
    profile = make_profile(make_curve(TEMPS, FRACTIONS))
    assert profile.power_fraction_at(temperature) == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (-10.0, 1.0),  # below 25 degC -> value at lower edge
        (80.0, 0.5),  # above 60 degC -> value at upper edge
    ],
)
def test_clamping_curve_holds_edge_values(temperature, expected):
    profile = make_profile(make_curve(TEMPS, FRACTIONS))
    assert profile.power_fraction_at(temperature) == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (30.0, 1.0),  # nearest breakpoint is 25
        (32.5, 1.0),  # exactly between 25 and 40 -> lower one
        (35.0, 0.9),  # nearest breakpoint is 40
        (55.0, 0.5),  # nearest breakpoint is 60
    ],
)
def test_nearest_derating_takes_nearest_breakpoint(temperature, expected):
    curve = make_curve(TEMPS, FRACTIONS, interpolation=CurveInterpolation.NEAREST)
    assert make_profile(curve).power_fraction_at(temperature) == pytest.approx(expected)


def test_none_interpolation_returns_value_at_exact_breakpoint():
    curve = make_curve(TEMPS, FRACTIONS, interpolation=CurveInterpolation.NONE)
    # 40 degC is a breakpoint with value 0.9
    assert make_profile(curve).power_fraction_at(40.0) == pytest.approx(0.9)


def test_rejecting_curve_returns_value_inside_range():
    curve = make_curve(TEMPS, FRACTIONS, out_of_range=OutOfRangeBehavior.REJECT)
    # 0.9 + 10/20 * (0.5-0.9) = 0.7
    assert make_profile(curve).power_fraction_at(50.0) == pytest.approx(0.7)


@pytest.mark.parametrize("nominal_power_w", [None, 800.0, 10000.0])
def test_result_is_fraction_independent_of_nominal_power(nominal_power_w):
    profile = make_profile(make_curve(TEMPS, FRACTIONS), nominal_power_w=nominal_power_w)
    # 0.9 + 10/20 * (-0.4) = 0.7, a fraction and not watts
    assert profile.power_fraction_at(50.0) == pytest.approx(0.7)


def test_accepts_numpy_scalar_temperature():
    profile = make_profile(make_curve(TEMPS, FRACTIONS))
    # 0.9 + 10/20 * (-0.4) = 0.7
    assert profile.power_fraction_at(np.float64(50.0)) == pytest.approx(0.7)


# NOT SETTLED: a derating curve can yield None (REJECT out of range, or NONE between breakpoints) while the method returns float; should it then return None, 1.0, another fraction, or raise?
