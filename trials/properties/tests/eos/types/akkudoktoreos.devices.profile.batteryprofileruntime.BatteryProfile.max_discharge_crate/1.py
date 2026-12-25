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

# Temperature rows: -10, 0, 10, 20 degC. SOC columns: 0, 25, 50, 75, 100 %.
# Cell value = 0.1 * (row + 1) + 0.01 * column.
DISCHARGE_GRID = np.array(
    [
        [0.10, 0.11, 0.12, 0.13, 0.14],
        [0.20, 0.21, 0.22, 0.23, 0.24],
        [0.30, 0.31, 0.32, 0.33, 0.34],
        [0.40, 0.41, 0.42, 0.43, 0.44],
    ]
)


def make_map(grid, **kwargs):
    return PrecomputedChargeDischargeLimitMap(
        grid=grid,
        t_min=-10.0,
        t_step=10.0,
        s_min=0.0,
        s_step=25.0,
        n_temp=4,
        n_soc=5,
        **kwargs,
    )


def make_efficiency_curve():
    # Constant efficiency of 0.95 between 0 C and 1 C.
    return PrecomputedEfficiencyCurve(
        x=(0.0, 1.0),
        y=(0.95, 0.95),
        interpolation=CurveInterpolation.LINEAR,
        out_of_range_behavior=OutOfRangeBehavior.CLAMP_TO_NEAREST,
        slopes=(0.0,),
        intercepts=(0.95,),
        midpoints=(0.5,),
    )


def make_profile(**map_kwargs):
    return BatteryProfile(
        battery_model="test-battery",
        chemistry=None,
        nominal_voltage_v=None,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=make_efficiency_curve(),
        discharge_efficiency=make_efficiency_curve(),
        limit_unit="c_rate",
        charge_map=make_map(DISCHARGE_GRID + 5.0),
        discharge_map=make_map(DISCHARGE_GRID.copy(), **map_kwargs),
    )


@pytest.mark.parametrize(
    "temperature, soc, expected",
    [
        (-10.0, 0.0, 0.10),  # row 0, column 0: 0.1*1 + 0.00
        (0.0, 25.0, 0.21),  # row 1, column 1: 0.1*2 + 0.01
        (10.0, 75.0, 0.33),  # row 2, column 3: 0.1*3 + 0.03
        (20.0, 100.0, 0.44),  # row 3, column 4: 0.1*4 + 0.04
    ],
)
def test_returns_discharge_value_at_grid_points(temperature, soc, expected):
    result = make_profile().max_discharge_crate(temperature, soc)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, soc, expected",
    [
        # (7+10)/10 = 1.7 -> row 2; 60/25 = 2.4 -> column 2
        (7.0, 60.0, 0.32),
        # (3+10)/10 = 1.3 -> row 1; 70/25 = 2.8 -> column 3
        (3.0, 70.0, 0.23),
        # (-8+10)/10 = 0.2 -> row 0; 90/25 = 3.6 -> column 4
        (-8.0, 90.0, 0.14),
    ],
)
def test_uses_nearest_grid_cell(temperature, soc, expected):
    result = make_profile().max_discharge_crate(temperature, soc)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, soc",
    [(-40.0, 50.0), (60.0, 50.0), (10.0, -30.0), (10.0, 140.0)],
)
def test_outside_grid_without_fill_returns_none(temperature, soc):
    assert make_profile().max_discharge_crate(temperature, soc) is None


@pytest.mark.parametrize(
    "temperature, soc",
    [(-40.0, 50.0), (60.0, 50.0), (10.0, -30.0), (10.0, 140.0)],
)
def test_outside_grid_with_fill_returns_fill(temperature, soc):
    result = make_profile(fill=0.07).max_discharge_crate(temperature, soc)
    assert result == pytest.approx(0.07)  # the configured fill value


@pytest.mark.parametrize(
    "temperature, soc, expected",
    [
        (-40.0, 50.0, 0.12),  # clamped to row 0, column 2
        (60.0, 50.0, 0.42),  # clamped to row 3, column 2
        (10.0, -30.0, 0.30),  # row 2, clamped to column 0
        (10.0, 140.0, 0.34),  # row 2, clamped to column 4
        (60.0, 140.0, 0.44),  # clamped to row 3, column 4
    ],
)
def test_clamp_moves_query_to_nearest_edge(temperature, soc, expected):
    result = make_profile(clamp=True).max_discharge_crate(temperature, soc)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("temperature", [-3.1, 13.1])
def test_temperature_beyond_cutoff_is_inhibited_before_rounding(temperature):
    # Both lie outside [-3, 13] although their nearest rows (0 and 10) are inside.
    profile = make_profile(allowed_min_degC=-3.0, allowed_max_degC=13.0)
    assert profile.max_discharge_crate(temperature, 50.0) is None


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (-3.0, 0.22),  # (-3+10)/10 = 0.7 -> row 1, column 2
        (13.0, 0.32),  # (13+10)/10 = 2.3 -> row 2, column 2
    ],
)
def test_cutoffs_are_inclusive(temperature, expected):
    profile = make_profile(allowed_min_degC=-3.0, allowed_max_degC=13.0)
    assert profile.max_discharge_crate(temperature, 50.0) == pytest.approx(expected)


@pytest.mark.parametrize("temperature", [-40.0, 60.0])
def test_cutoff_applies_despite_clamp(temperature):
    profile = make_profile(clamp=True, allowed_min_degC=-10.0, allowed_max_degC=20.0)
    assert profile.max_discharge_crate(temperature, 50.0) is None


@pytest.mark.parametrize("temperature", [-40.0, 60.0])
def test_cutoff_applies_despite_fill(temperature):
    profile = make_profile(fill=0.07, allowed_min_degC=-10.0, allowed_max_degC=20.0)
    assert profile.max_discharge_crate(temperature, 50.0) is None


def test_points_return_value_at_exact_breakpoint():
    profile = make_profile(points={(10.0, 50.0): 0.32})
    assert profile.max_discharge_crate(10.0, 50.0) == pytest.approx(0.32)  # stored point


@pytest.mark.parametrize("temperature, soc", [(11.0, 50.0), (10.0, 51.0)])
def test_points_return_none_between_breakpoints(temperature, soc):
    profile = make_profile(points={(10.0, 50.0): 0.32})
    assert profile.max_discharge_crate(temperature, soc) is None


# LOOKS WRONG: the method is named max_discharge_crate, but BatteryProfile.limit_unit says limit accessors return values in a configurable unit; I would expect either a unit-neutral name or a guaranteed C-rate, because a caller could read a non-C-rate value as a C-rate.
# LOOKS WRONG: PrecomputedChargeDischargeLimitMap.fill says a float fill is "used for clamp-to-edge semantics", but one constant cannot reproduce differing edge values and a separate clamp flag exists; I would expect that remark to be removed.

# NOT SETTLED: max_discharge_power_w is described as an absolute discharge limit; should max_discharge_crate cap its result by it (and with which capacity to convert W to C-rate), or is that left to the caller?
# NOT SETTLED: should max_discharge_crate return None below technical_min_soc_percent even if the map has a value there, or is enforcing the technical SOC limits left to the caller?
