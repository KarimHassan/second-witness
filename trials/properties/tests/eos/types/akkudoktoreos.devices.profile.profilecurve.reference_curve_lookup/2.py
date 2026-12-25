import numpy as np
import pytest

from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    reference_curve_lookup,
)

X = [0.0, 2.0, 6.0, 7.0]
Y = [10.0, 30.0, -10.0, 5.0]

ALL_INTERPOLATIONS = [
    CurveInterpolation.LINEAR,
    CurveInterpolation.NEAREST,
    CurveInterpolation.NONE,
]
ALL_BEHAVIORS = [
    OutOfRangeBehavior.CLAMP_TO_NEAREST,
    OutOfRangeBehavior.REJECT,
]


def lookup(query, interpolation, behavior=OutOfRangeBehavior.REJECT, x=X, y=Y):
    return reference_curve_lookup(x, y, interpolation, behavior, query)


@pytest.mark.parametrize("interpolation", ALL_INTERPOLATIONS)
@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize(
    "query, expected",
    [
        (0.0, 10.0),  # first breakpoint: y[0]
        (2.0, 30.0),  # second breakpoint: y[1]
        (6.0, -10.0),  # third breakpoint: y[2]
        (7.0, 5.0),  # last breakpoint: y[3]
    ],
)
def test_exact_breakpoints_return_their_values(interpolation, behavior, query, expected):
    assert lookup(query, interpolation, behavior) == pytest.approx(expected)


@pytest.mark.parametrize(
    "query, expected",
    [
        (0.5, 15.0),  # 10 + (0.5 - 0)/(2 - 0) * (30 - 10) = 10 + 0.25*20
        (1.0, 20.0),  # 10 + 0.5*20
        (3.0, 20.0),  # 30 + (3 - 2)/(6 - 2) * (-10 - 30) = 30 - 0.25*40
        (5.0, 0.0),  # 30 - 0.75*40
        (6.5, -2.5),  # -10 + (6.5 - 6)/(7 - 6) * (5 - -10) = -10 + 0.5*15
    ],
)
@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
def test_linear_interpolates_between_neighbours(behavior, query, expected):
    result = lookup(query, CurveInterpolation.LINEAR, behavior)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "query, expected",
    [
        (0.5, 10.0),  # distances 0.5 and 1.5: nearest x=0
        (1.5, 30.0),  # distances 1.5 and 0.5: nearest x=2
        (3.5, 30.0),  # distances 1.5 and 2.5: nearest x=2
        (4.5, -10.0),  # distances 2.5 and 1.5: nearest x=6
        (6.25, -10.0),  # distances 0.25 and 0.75: nearest x=6
        (6.75, 5.0),  # distances 0.75 and 0.25: nearest x=7
    ],
)
@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
def test_nearest_takes_closest_breakpoint(behavior, query, expected):
    result = lookup(query, CurveInterpolation.NEAREST, behavior)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "query, expected",
    [
        (1.0, 10.0),  # halfway between 0 and 2: lower, y[0]
        (4.0, 30.0),  # halfway between 2 and 6: lower, y[1]
        (6.5, -10.0),  # halfway between 6 and 7: lower, y[2]
    ],
)
def test_nearest_tie_takes_lower_breakpoint(query, expected):
    assert lookup(query, CurveInterpolation.NEAREST) == pytest.approx(expected)


@pytest.mark.parametrize("query", [0.5, 1.0, 3.0, 5.999, 6.5])
@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
def test_none_returns_none_between_breakpoints(behavior, query):
    assert lookup(query, CurveInterpolation.NONE, behavior) is None


@pytest.mark.parametrize("interpolation", ALL_INTERPOLATIONS)
@pytest.mark.parametrize("query", [-100.0, -0.5, 7.5, 100.0])
def test_reject_returns_none_outside_range(interpolation, query):
    assert lookup(query, interpolation, OutOfRangeBehavior.REJECT) is None


@pytest.mark.parametrize(
    "interpolation", [CurveInterpolation.LINEAR, CurveInterpolation.NEAREST]
)
@pytest.mark.parametrize(
    "query, expected",
    [
        (-100.0, 10.0),  # below the range: left edge y[0]
        (-0.5, 10.0),  # below the range: left edge y[0]
        (7.5, 5.0),  # above the range: right edge y[-1]
        (100.0, 5.0),  # above the range: right edge y[-1]
    ],
)
def test_clamp_returns_edge_value_outside_range(interpolation, query, expected):
    result = lookup(query, interpolation, OutOfRangeBehavior.CLAMP_TO_NEAREST)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "interpolation, expected",
    [
        (CurveInterpolation.LINEAR, 2.5),  # 1 + (-1 - -4)/(0 - -4) * (3 - 1) = 1 + 0.75*2
        (CurveInterpolation.NEAREST, 3.0),  # distances 3 and 1: nearest x=0
        (CurveInterpolation.NONE, None),  # -1 is not a breakpoint
    ],
)
def test_negative_breakpoints(interpolation, expected):
    result = lookup(-1.0, interpolation, x=[-4.0, 0.0], y=[1.0, 3.0])
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_accepts_different_sequence_types(container):
    result = lookup(3.0, CurveInterpolation.LINEAR, x=container(X), y=container(Y))
    assert result == pytest.approx(20.0)  # 30 - 0.25*40


def test_inputs_are_not_modified():
    x = list(X)
    y = list(Y)
    lookup(3.0, CurveInterpolation.LINEAR, x=x, y=y)
    assert x == X
    assert y == Y


# LOOKS WRONG: CLAMP_TO_NEAREST says an out-of-range query returns the edge value, but NONE and "Returns" say any non-breakpoint yields None; one should state which takes precedence, as these conflict for NONE with clamping (left untested).
# LOOKS WRONG: OutOfRangeBehavior applies to queries "outside the axis range but inside cutoffs", but this function takes no cutoffs; I would expect it to say simply outside the breakpoints, or to define the cutoffs.
