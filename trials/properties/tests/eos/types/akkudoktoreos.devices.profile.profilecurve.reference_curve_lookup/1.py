import numpy as np
import pytest

from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    reference_curve_lookup,
)

X = [0.0, 10.0, 30.0, 60.0]
Y = [5.0, 25.0, 15.0, 45.0]

ALL_INTERPOLATIONS = [
    CurveInterpolation.LINEAR,
    CurveInterpolation.NEAREST,
    CurveInterpolation.NONE,
]
ALL_BEHAVIORS = [
    OutOfRangeBehavior.CLAMP_TO_NEAREST,
    OutOfRangeBehavior.REJECT,
]


@pytest.mark.parametrize("interpolation", ALL_INTERPOLATIONS)
@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize(
    "query, expected",
    [
        (0.0, 5.0),  # first breakpoint, y[0]
        (10.0, 25.0),  # y[1]
        (30.0, 15.0),  # y[2]
        (60.0, 45.0),  # last breakpoint, y[3]
    ],
)
def test_exact_breakpoint_returns_its_value(interpolation, behavior, query, expected):
    result = reference_curve_lookup(X, Y, interpolation, behavior, query)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize(
    "query, expected",
    [
        (5.0, 15.0),  # 5 + (25 - 5) * (5 - 0) / 10 = 15
        (2.5, 10.0),  # 5 + 20 * 2.5 / 10 = 10
        (15.0, 22.5),  # 25 + (15 - 25) * (15 - 10) / 20 = 22.5
        (25.0, 17.5),  # 25 - 10 * 15 / 20 = 17.5
        (40.0, 25.0),  # 15 + (45 - 15) * (40 - 30) / 30 = 25
        (59.0, 44.0),  # 15 + 30 * 29 / 30 = 44
    ],
)
def test_linear_interpolation(behavior, query, expected):
    result = reference_curve_lookup(X, Y, CurveInterpolation.LINEAR, behavior, query)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize(
    "query, expected",
    [
        (4.0, 5.0),  # distances 4 and 6, take x=0
        (6.0, 25.0),  # distances 6 and 4, take x=10
        (19.0, 25.0),  # distances 9 and 11, take x=10
        (21.0, 15.0),  # distances 11 and 9, take x=30
        (44.0, 15.0),  # distances 14 and 16, take x=30
        (46.0, 45.0),  # distances 16 and 14, take x=60
    ],
)
def test_nearest_takes_closest_breakpoint(behavior, query, expected):
    result = reference_curve_lookup(X, Y, CurveInterpolation.NEAREST, behavior, query)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize(
    "query, expected",
    [
        (5.0, 5.0),  # midway between 0 and 10, lower is x=0
        (20.0, 25.0),  # midway between 10 and 30, lower is x=10
        (45.0, 15.0),  # midway between 30 and 60, lower is x=30
    ],
)
def test_nearest_tie_takes_lower_breakpoint(behavior, query, expected):
    result = reference_curve_lookup(X, Y, CurveInterpolation.NEAREST, behavior, query)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize("query", [1.0, 5.0, 20.0, 45.0, 59.0])
def test_none_interpolation_between_breakpoints_returns_none(behavior, query):
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)
    assert result is None


@pytest.mark.parametrize("interpolation", ALL_INTERPOLATIONS)
@pytest.mark.parametrize("query", [-100.0, -0.5, 60.5, 1000.0])
def test_reject_outside_range_returns_none(interpolation, query):
    result = reference_curve_lookup(X, Y, interpolation, OutOfRangeBehavior.REJECT, query)
    assert result is None


@pytest.mark.parametrize(
    "interpolation", [CurveInterpolation.LINEAR, CurveInterpolation.NEAREST]
)
@pytest.mark.parametrize(
    "query, expected",
    [
        (-100.0, 5.0),  # below x[0], nearest edge value y[0]
        (-0.5, 5.0),  # y[0]
        (60.5, 45.0),  # above x[-1], nearest edge value y[-1]
        (1000.0, 45.0),  # y[-1]
    ],
)
def test_clamp_outside_range_returns_edge_value(interpolation, query, expected):
    result = reference_curve_lookup(
        X, Y, interpolation, OutOfRangeBehavior.CLAMP_TO_NEAREST, query
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "query, expected",
    [
        (-15.0, -4.0),  # midway between -20 and -10: -8 + (0 - -8) * 0.5 = -4
        (0.0, 2.0),  # midway between -10 and 10: 0 + (4 - 0) * 0.5 = 2
    ],
)
def test_linear_with_negative_axis_and_values(query, expected):
    result = reference_curve_lookup(
        [-20.0, -10.0, 10.0],
        [-8.0, 0.0, 4.0],
        CurveInterpolation.LINEAR,
        OutOfRangeBehavior.REJECT,
        query,
    )
    assert result == pytest.approx(expected)


def test_accepts_numpy_arrays():
    result = reference_curve_lookup(
        np.array(X),
        np.array(Y),
        CurveInterpolation.LINEAR,
        OutOfRangeBehavior.REJECT,
        5.0,
    )
    assert result == pytest.approx(15.0)  # 5 + 20 * 5 / 10 = 15


def test_does_not_modify_inputs():
    x = list(X)
    y = list(Y)
    reference_curve_lookup(
        x, y, CurveInterpolation.LINEAR, OutOfRangeBehavior.CLAMP_TO_NEAREST, 15.0
    )
    assert x == X
    assert y == Y


# LOOKS WRONG: NONE interpolation returns None for any non-breakpoint, but CLAMP_TO_NEAREST returns the edge value outside the range; I would expect one to be stated as taking precedence, because they conflict for an outside query.
# LOOKS WRONG: OutOfRangeBehavior applies to queries "outside the axis range but inside cutoffs", but this function takes no cutoffs; I would expect it to apply to every query outside x, or a cutoff parameter.

# NOT SETTLED: "exact breakpoint" for NONE interpolation: should a query differing only by floating-point rounding (e.g. 0.1 + 0.2 against 0.3) match, or is strict equality required?
