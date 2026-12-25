import numpy as np
import pytest

from akkudoktoreos.devices.profile.inverterprofile import InverterProfile
from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    PrecomputedCurve,
)


def make_curve(
    x,
    y,
    interpolation=CurveInterpolation.LINEAR,
    out_of_range=OutOfRangeBehavior.CLAMP_TO_NEAREST,
):
    """Build a curve with coefficients derived from y = slope * x + intercept."""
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


def make_profile(derating=None, nominal_power_w=5000.0):
    efficiency = make_curve((0.0, 1.0), (0.9, 0.96))
    return InverterProfile(
        inverter_model="test-inverter",
        nominal_power_w=nominal_power_w,
        max_ac_charge_power_w=None,
        ac_charge_limits_total_charge=False,
        dc_to_ac_efficiency=efficiency,
        ac_to_dc_efficiency=efficiency,
        power_derating=derating,
    )


DERATING_X = (25.0, 40.0, 60.0)
DERATING_Y = (1.0, 0.9, 0.5)


@pytest.mark.parametrize("temperature", [-40.0, 0.0, 25.0, 45.0, 90.0])
def test_without_derating_returns_one(temperature):
    # No derating curve: documented result is 1.0.
    assert make_profile().power_fraction_at(temperature) == 1.0


def test_generic_profile_without_derating_returns_one():
    # No derating curve: 1.0, also without a nominal power.
    assert make_profile(nominal_power_w=None).power_fraction_at(35.0) == 1.0


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (25.0, 1.0),  # first breakpoint
        (40.0, 0.9),  # second breakpoint
        (60.0, 0.5),  # third breakpoint
    ],
)
def test_linear_derating_at_breakpoints(temperature, expected):
    profile = make_profile(make_curve(DERATING_X, DERATING_Y))
    assert profile.power_fraction_at(temperature) == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (31.0, 0.96),  # 1.0 + (31-25)/(40-25) * (0.9-1.0) = 1.0 - 0.4*0.1
        (32.5, 0.95),  # 1.0 - 7.5/15 * 0.1
        (50.0, 0.7),  # 0.9 - 10/20 * 0.4
        (55.0, 0.6),  # 0.9 - 15/20 * 0.4
    ],
)
def test_linear_derating_between_breakpoints(temperature, expected):
    profile = make_profile(make_curve(DERATING_X, DERATING_Y))
    assert profile.power_fraction_at(temperature) == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (-30.0, 0.8),  # below range: clamp to the value at -10
        (0.0, 0.85),  # 0.8 + (0-(-10))/(10-(-10)) * 0.1
        (5.0, 0.875),  # 0.8 + 15/20 * 0.1
        (40.0, 0.9),  # above range: clamp to the value at 10
    ],
)
def test_linear_derating_negative_temperatures_and_clamping(temperature, expected):
    profile = make_profile(make_curve((-10.0, 10.0), (0.8, 0.9)))
    assert profile.power_fraction_at(temperature) == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (30.0, 1.0),  # nearest breakpoint is 25
        (32.5, 1.0),  # tie between 25 and 40: lower one
        (35.0, 0.9),  # nearest breakpoint is 40
        (49.0, 0.9),  # nearest breakpoint is 40
        (51.0, 0.5),  # nearest breakpoint is 60
        (10.0, 1.0),  # below range: clamp to first value
        (75.0, 0.5),  # above range: clamp to last value
    ],
)
def test_nearest_derating(temperature, expected):
    curve = make_curve(DERATING_X, DERATING_Y, interpolation=CurveInterpolation.NEAREST)
    assert make_profile(curve).power_fraction_at(temperature) == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, expected",
    [(25.0, 1.0), (40.0, 0.9), (60.0, 0.5)],  # exact breakpoint values
)
def test_exact_only_derating_at_breakpoints(temperature, expected):
    curve = make_curve(DERATING_X, DERATING_Y, interpolation=CurveInterpolation.NONE)
    assert make_profile(curve).power_fraction_at(temperature) == pytest.approx(expected)


def test_rejecting_curve_still_interpolates_inside_range():
    curve = make_curve(DERATING_X, DERATING_Y, out_of_range=OutOfRangeBehavior.REJECT)
    # 0.9 - 10/20 * 0.4 = 0.7
    assert make_profile(curve).power_fraction_at(50.0) == pytest.approx(0.7)


def test_numpy_temperature_input():
    profile = make_profile(make_curve(DERATING_X, DERATING_Y))
    # 0.9 - 10/20 * 0.4 = 0.7
    assert profile.power_fraction_at(np.float64(50.0)) == pytest.approx(0.7)


def test_result_is_fraction_not_power():
    curve = make_curve(DERATING_X, DERATING_Y)
    small = make_profile(curve, nominal_power_w=1000.0)
    large = make_profile(curve, nominal_power_w=10000.0)
    # The fraction at 50 degC is 0.7 whatever the nominal power is.
    assert small.power_fraction_at(50.0) == pytest.approx(0.7)
    assert large.power_fraction_at(50.0) == pytest.approx(0.7)


# NOT SETTLED: A derating curve can yield None (REJECT outside its range, or NONE between breakpoints), so should power_fraction_at then return 1.0, 0.0, None or raise an error?
