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

# Rows: temperature 0, 10, 20 degC. Columns: SOC 20, 35, 50, 65, 80 %.
DISCHARGE_GRID = np.array(
    [
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.6, 0.7, 0.8, 0.9, 1.0],
        [1.1, 1.2, 1.3, 1.4, 1.5],
    ]
)


def make_curve():
    return PrecomputedEfficiencyCurve(
        x=(0.0, 1.0),
        y=(0.95, 0.95),
        interpolation=CurveInterpolation.LINEAR,
        out_of_range_behavior=OutOfRangeBehavior.CLAMP_TO_NEAREST,
        slopes=(0.0,),
        intercepts=(0.95,),
        midpoints=(0.5,),
    )


def make_map(grid=DISCHARGE_GRID, **kwargs):
    params = dict(
        grid=grid,
        t_min=0.0,
        t_step=10.0,
        s_min=20.0,
        s_step=15.0,
        n_temp=3,
        n_soc=5,
    )
    params.update(kwargs)
    return PrecomputedChargeDischargeLimitMap(**params)


def make_profile(discharge_map=None, charge_map=None):
    return BatteryProfile(
        battery_model="test",
        chemistry=None,
        nominal_voltage_v=None,
        max_charge_power_w=None,
        max_discharge_power_w=None,
        technical_min_soc_percent=0.0,
        technical_max_soc_percent=100.0,
        charge_efficiency=make_curve(),
        discharge_efficiency=make_curve(),
        limit_unit="C",
        charge_map=charge_map if charge_map is not None else make_map(DISCHARGE_GRID + 5.0),
        discharge_map=discharge_map if discharge_map is not None else make_map(),
    )


@pytest.mark.parametrize(
    "temperature, soc, expected",
    [
        (0.0, 20.0, 0.1),  # row (0-0)/10=0, col (20-20)/15=0
        (10.0, 50.0, 0.8),  # row (10-0)/10=1, col (50-20)/15=2
        (20.0, 80.0, 1.5),  # row (20-0)/10=2, col (80-20)/15=4
        (0.0, 80.0, 0.5),  # row 0, col 4
        (20.0, 20.0, 1.1),  # row 2, col 0
    ],
)
def test_grid_points(temperature, soc, expected):
    result = make_profile().max_discharge_crate(temperature, soc)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "temperature, soc, expected",
    [
        (3.0, 38.0, 0.2),  # row 0.3 -> 0, col 18/15=1.2 -> 1
        (8.0, 46.0, 0.8),  # row 0.8 -> 1, col 26/15=1.73 -> 2
        (17.0, 68.0, 1.4),  # row 1.7 -> 2, col 48/15=3.2 -> 3
        (12.0, 77.0, 1.0),  # row 1.2 -> 1, col 57/15=3.8 -> 4
    ],
)
def test_nearest_grid_cell(temperature, soc, expected):
    result = make_profile().max_discharge_crate(temperature, soc)
    assert result == pytest.approx(expected)


def test_uses_discharge_map_not_charge_map():
    profile = make_profile(
        discharge_map=make_map(np.full((3, 5), 0.4)),
        charge_map=make_map(np.full((3, 5), 2.0)),
    )
    # every discharge cell is 0.4
    assert profile.max_discharge_crate(10.0, 50.0) == pytest.approx(0.4)


@pytest.mark.parametrize(
    "temperature, soc",
    [
        (-30.0, 50.0),  # 3 rows below t_min=0
        (50.0, 50.0),  # 3 rows above t_max=0+2*10=20
        (10.0, 0.0),  # below s_min=20 by more than one step of 15
        (10.0, 100.0),  # above s_max=20+4*15=80 by more than one step
    ],
)
def test_outside_grid_without_fill_is_none(temperature, soc):
    assert make_profile().max_discharge_crate(temperature, soc) is None


@pytest.mark.parametrize(
    "temperature, soc",
    [(-30.0, 50.0), (50.0, 50.0), (10.0, 0.0), (10.0, 100.0)],
)
def test_outside_grid_returns_fill(temperature, soc):
    profile = make_profile(make_map(fill=0.05))
    # outside the grid -> fill = 0.05
    assert profile.max_discharge_crate(temperature, soc) == pytest.approx(0.05)


@pytest.mark.parametrize(
    "temperature, soc, expected",
    [
        (-30.0, 50.0, 0.3),  # clamp to (0, 50): row 0, col 2
        (50.0, 50.0, 1.3),  # clamp to (20, 50): row 2, col 2
        (10.0, 0.0, 0.6),  # clamp to (10, 20): row 1, col 0
        (10.0, 100.0, 1.0),  # clamp to (10, 80): row 1, col 4
        (50.0, 100.0, 1.5),  # clamp to (20, 80): row 2, col 4
    ],
)
def test_clamp_uses_nearest_edge(temperature, soc, expected):
    profile = make_profile(make_map(clamp=True))
    assert profile.max_discharge_crate(temperature, soc) == pytest.approx(expected)


@pytest.mark.parametrize("temperature", [1.9, 18.1])
def test_cutoff_checked_on_exact_temperature(temperature):
    profile = make_profile(make_map(allowed_min_degC=2.0, allowed_max_degC=18.0))
    # 1.9 < 2.0 and 18.1 > 18.0, although both round to an allowed-looking cell
    assert profile.max_discharge_crate(temperature, 50.0) is None


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (2.0, 0.3),  # inclusive; row 0.2 -> 0, col 2
        (18.0, 1.3),  # inclusive; row 1.8 -> 2, col 2
    ],
)
def test_cutoffs_are_inclusive(temperature, expected):
    profile = make_profile(make_map(allowed_min_degC=2.0, allowed_max_degC=18.0))
    assert profile.max_discharge_crate(temperature, 50.0) == pytest.approx(expected)


@pytest.mark.parametrize("temperature", [-30.0, 50.0])
def test_cutoff_overrides_clamp_and_fill(temperature):
    profile = make_profile(
        make_map(clamp=True, fill=0.05, allowed_min_degC=0.0, allowed_max_degC=20.0)
    )
    # hard cutoff inhibits discharge regardless of clamp or fill
    assert profile.max_discharge_crate(temperature, 50.0) is None


def test_points_exact_breakpoint():
    profile = make_profile(make_map(points={(10.0, 50.0): 0.75, (20.0, 80.0): 0.25}))
    # exact key (10, 50) -> 0.75
    assert profile.max_discharge_crate(10.0, 50.0) == pytest.approx(0.75)


def test_points_non_breakpoint_is_none():
    profile = make_profile(make_map(points={(10.0, 50.0): 0.75}))
    # (11, 50) is not a breakpoint and there is no interpolation
    assert profile.max_discharge_crate(11.0, 50.0) is None


# LOOKS WRONG: the method is named max_discharge_crate (a C-rate), but limit_unit says it defines the unit of the limit accessors; I would expect either always C-rate or a unit-neutral name, since a caller could read another unit as a C-rate.
# LOOKS WRONG: fill is described as "used for clamp-to-edge semantics", but a separate clamp flag moves queries to the nearest edge; one constant fill cannot reproduce edge values that vary along the edge.
# NOT SETTLED: technical_min_soc_percent and technical_max_soc_percent: should this method itself return None outside them, or are they only reflected through the precomputed map or enforced by the caller?
