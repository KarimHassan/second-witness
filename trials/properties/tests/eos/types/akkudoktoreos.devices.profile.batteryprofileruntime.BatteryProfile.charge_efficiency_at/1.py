import numpy as np
import pytest

from akkudoktoreos.devices.profile.batteryprofileruntime import (
    BatteryProfile,
    PrecomputedChargeDischargeLimitMap,
    PrecomputedEfficiencyCurve,
)
from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
)

X = (0.25, 0.5, 1.0)
Y = (0.90, 0.98, 0.94)


def make_curve(
    interpolation=CurveInterpolation.LINEAR,
    out_of_range=OutOfRangeBehavior.REJECT,
    y=Y,
):
    slopes = tuple((y[i + 1] - y[i]) / (X[i + 1] - X[i]) for i in range(len(X) - 1))
    intercepts = tuple(y[i] - slopes[i] * X[i] for i in range(len(X) - 1))
    midpoints = tuple((X[i] + X[i + 1]) / 2 for i in range(len(X) - 1))
    return PrecomputedEfficiencyCurve(
        x=X,
        y=y,
        interpolation=interpolation,
        out_of_range_behavior=out_of_range,
        slopes=slopes,
        intercepts=intercepts,
        midpoints=midpoints,
    )


def make_profile(charge_curve, nominal_capacity_wh=None):
    limit_map = PrecomputedChargeDischargeLimitMap(
        grid=np.array([[1.0]]),
        t_min=25.0,
        t_step=1.0,
        s_min=50.0,
        s_step=1.0,
        n_temp=1,
        n_soc=1,
    )
    return BatteryProfile(
        battery_model="test-battery",
        chemistry=None,
        nominal_voltage_v=None,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=charge_curve,
        # Deliberately different values, to detect use of the wrong curve.
        discharge_efficiency=make_curve(y=(0.50, 0.60, 0.70)),
        limit_unit="c_rate",
        charge_map=limit_map,
        discharge_map=limit_map,
        nominal_capacity_wh=nominal_capacity_wh,
    )


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.25, 0.90),  # first breakpoint
        (0.5, 0.98),  # middle breakpoint
        (1.0, 0.94),  # last breakpoint
        (0.3125, 0.92),  # 0.90 + (0.98-0.90) * (0.3125-0.25)/0.25 = 0.90 + 0.02
        (0.375, 0.94),  # 0.90 + (0.98-0.90) * 0.5 = 0.94
        (0.75, 0.96),  # 0.98 + (0.94-0.98) * 0.5 = 0.96
        (0.875, 0.95),  # 0.98 + (0.94-0.98) * 0.75 = 0.95
    ],
)
def test_linear_interpolation_inside_curve(c_rate, expected):
    profile = make_profile(make_curve())
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize("c_rate", [0.1, 0.2, 1.2, 3.0])
def test_linear_reject_outside_curve_returns_none(c_rate):
    profile = make_profile(make_curve())
    assert profile.charge_efficiency_at(c_rate) is None


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.1, 0.90),  # below 0.25: lower edge value
        (3.0, 0.94),  # above 1.0: upper edge value
    ],
)
def test_linear_clamp_outside_curve_returns_edge_value(c_rate, expected):
    profile = make_profile(make_curve(out_of_range=OutOfRangeBehavior.CLAMP_TO_NEAREST))
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.3, 0.90),  # |0.3-0.25| = 0.05 < |0.5-0.3| = 0.20
        (0.45, 0.98),  # |0.5-0.45| = 0.05 < |0.45-0.25| = 0.20
        (0.7, 0.98),  # |0.7-0.5| = 0.20 < |1.0-0.7| = 0.30
        (0.8, 0.94),  # |1.0-0.8| = 0.20 < |0.8-0.5| = 0.30
        (0.375, 0.90),  # (0.25+0.5)/2 = 0.375: tie takes the lower breakpoint
        (0.75, 0.98),  # (0.5+1.0)/2 = 0.75: tie takes the lower breakpoint
    ],
)
def test_nearest_takes_closest_breakpoint(c_rate, expected):
    profile = make_profile(make_curve(interpolation=CurveInterpolation.NEAREST))
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize("c_rate", [0.1, 3.0])
def test_nearest_reject_outside_curve_returns_none(c_rate):
    profile = make_profile(make_curve(interpolation=CurveInterpolation.NEAREST))
    assert profile.charge_efficiency_at(c_rate) is None


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.1, 0.90),  # below 0.25: lower edge value
        (3.0, 0.94),  # above 1.0: upper edge value
    ],
)
def test_nearest_clamp_outside_curve_returns_edge_value(c_rate, expected):
    profile = make_profile(
        make_curve(
            interpolation=CurveInterpolation.NEAREST,
            out_of_range=OutOfRangeBehavior.CLAMP_TO_NEAREST,
        )
    )
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.25, 0.90),  # exact breakpoint
        (0.5, 0.98),  # exact breakpoint
        (1.0, 0.94),  # exact breakpoint
    ],
)
def test_no_interpolation_breakpoint_returns_value(c_rate, expected):
    profile = make_profile(make_curve(interpolation=CurveInterpolation.NONE))
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize("out_of_range", list(OutOfRangeBehavior))
@pytest.mark.parametrize("c_rate", [0.1, 0.375, 0.75, 3.0])
def test_no_interpolation_non_breakpoint_returns_none(c_rate, out_of_range):
    profile = make_profile(
        make_curve(interpolation=CurveInterpolation.NONE, out_of_range=out_of_range)
    )
    assert profile.charge_efficiency_at(c_rate) is None


@pytest.mark.parametrize("capacity_wh", [None, 1000.0, 20000.0])
def test_c_rate_axis_independent_of_capacity_without_scaling(capacity_wh):
    profile = make_profile(make_curve(), nominal_capacity_wh=capacity_wh)
    # 0.98 + (0.94-0.98) * (0.75-0.5)/0.5 = 0.96
    assert profile.charge_efficiency_at(0.75) == pytest.approx(0.96)


# LOOKS WRONG: CLAMP_TO_NEAREST is said to return the edge value outside the breakpoints, I would expect it to exempt NONE curves, because NONE and this method say any non-breakpoint yields None.

# NOT SETTLED: scale_efficiency_curves and efficiency_reference_capacity_wh are undocumented while the curve's C-rate axis is called independent of installed capacity; how, if at all, do they change the C-rate or efficiency used by charge_efficiency_at?
