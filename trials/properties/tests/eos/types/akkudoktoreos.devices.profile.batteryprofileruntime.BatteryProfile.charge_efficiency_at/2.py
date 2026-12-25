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

# Binary-exact breakpoints, so that midpoints (0.5 and 1.25) are exact ties.
X = (0.25, 0.75, 1.75)
Y = (0.90, 0.96, 0.80)


def make_curve(interpolation, out_of_range, x=X, y=Y):
    slopes = tuple((y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1))
    intercepts = tuple(y[i] - slopes[i] * x[i] for i in range(len(x) - 1))
    midpoints = tuple((x[i] + x[i + 1]) / 2 for i in range(len(x) - 1))
    return PrecomputedEfficiencyCurve(
        x=x,
        y=y,
        interpolation=interpolation,
        out_of_range_behavior=out_of_range,
        slopes=slopes,
        intercepts=intercepts,
        midpoints=midpoints,
    )


def make_profile(
    interpolation=CurveInterpolation.LINEAR,
    out_of_range=OutOfRangeBehavior.REJECT,
):
    limit_map = PrecomputedChargeDischargeLimitMap(
        grid=np.ones((2, 2)),
        t_min=0.0,
        t_step=10.0,
        s_min=0.0,
        s_step=100.0,
        n_temp=2,
        n_soc=2,
    )
    return BatteryProfile(
        battery_model="test-battery",
        chemistry=None,
        nominal_voltage_v=None,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=make_curve(interpolation, out_of_range),
        # Different values, to detect a mix-up of the two directions.
        discharge_efficiency=make_curve(interpolation, out_of_range, y=(0.50, 0.60, 0.70)),
        limit_unit="C",
        charge_map=limit_map,
        discharge_map=limit_map,
    )


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize("out_of_range", list(OutOfRangeBehavior))
@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.25, 0.90),  # first breakpoint: y[0]
        (0.75, 0.96),  # second breakpoint: y[1]
        (1.75, 0.80),  # last breakpoint: y[2]
    ],
)
def test_breakpoints_return_charge_values(interpolation, out_of_range, c_rate, expected):
    profile = make_profile(interpolation, out_of_range)
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize("out_of_range", list(OutOfRangeBehavior))
@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.375, 0.915),  # 0.90 + (0.375-0.25)/(0.75-0.25) * (0.96-0.90) = 0.90 + 0.25*0.06
        (0.5, 0.93),  # 0.90 + 0.5 * 0.06
        (1.0, 0.92),  # 0.96 + (1.0-0.75)/(1.75-0.75) * (0.80-0.96) = 0.96 - 0.25*0.16
        (1.5, 0.84),  # 0.96 - 0.75 * 0.16
    ],
)
def test_linear_interpolates_between_breakpoints(out_of_range, c_rate, expected):
    profile = make_profile(CurveInterpolation.LINEAR, out_of_range)
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize("out_of_range", list(OutOfRangeBehavior))
@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.375, 0.90),  # |0.375-0.25| = 0.125 < |0.75-0.375| = 0.375: y[0]
        (0.625, 0.96),  # nearest is 0.75: y[1]
        (1.0, 0.96),  # |1.0-0.75| = 0.25 < |1.75-1.0| = 0.75: y[1]
        (1.5, 0.80),  # nearest is 1.75: y[2]
    ],
)
def test_nearest_takes_nearest_breakpoint(out_of_range, c_rate, expected):
    profile = make_profile(CurveInterpolation.NEAREST, out_of_range)
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.5, 0.90),  # tie between 0.25 and 0.75: lower breakpoint, y[0]
        (1.25, 0.96),  # tie between 0.75 and 1.75: lower breakpoint, y[1]
    ],
)
def test_nearest_tie_takes_lower_breakpoint(c_rate, expected):
    profile = make_profile(CurveInterpolation.NEAREST)
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize("out_of_range", list(OutOfRangeBehavior))
@pytest.mark.parametrize("c_rate", [0.375, 0.5, 1.0, 1.5])
def test_no_interpolation_returns_none_between_breakpoints(out_of_range, c_rate):
    profile = make_profile(CurveInterpolation.NONE, out_of_range)
    assert profile.charge_efficiency_at(c_rate) is None


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize("c_rate", [0.125, 2.0, 5.0])
def test_reject_returns_none_outside_curve(interpolation, c_rate):
    profile = make_profile(interpolation, OutOfRangeBehavior.REJECT)
    assert profile.charge_efficiency_at(c_rate) is None


@pytest.mark.parametrize(
    "interpolation", [CurveInterpolation.LINEAR, CurveInterpolation.NEAREST]
)
@pytest.mark.parametrize(
    "c_rate, expected",
    [
        (0.125, 0.90),  # below 0.25: lower edge value y[0]
        (2.0, 0.80),  # above 1.75: upper edge value y[2]
        (5.0, 0.80),  # far above 1.75: upper edge value y[2]
    ],
)
def test_clamp_returns_edge_value_outside_curve(interpolation, c_rate, expected):
    profile = make_profile(interpolation, OutOfRangeBehavior.CLAMP_TO_NEAREST)
    assert profile.charge_efficiency_at(c_rate) == pytest.approx(expected)


@pytest.mark.parametrize("c_rate", [0.125, 2.0])
def test_no_interpolation_returns_none_outside_curve_even_with_clamp(c_rate):
    # The method documentation: no interpolation and no breakpoint gives None.
    profile = make_profile(CurveInterpolation.NONE, OutOfRangeBehavior.CLAMP_TO_NEAREST)
    assert profile.charge_efficiency_at(c_rate) is None


# LOOKS WRONG: CLAMP_TO_NEAREST is said to return the edge value outside the axis, but NONE interpolation and the method say a non-breakpoint gives None; I would expect the clamp documentation to state that NONE takes precedence, as these tests assume.

# NOT SETTLED: BatteryProfile has scale_efficiency_curves and efficiency_reference_capacity_wh with no description; when scaling is on, should charge_efficiency_at rescale the queried C-rate, and by what formula?
