import numpy as np
import pytest

from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    reference_curve_lookup,
)

# Uneven spacing and non-monotonic values, so index or neighbour mix-ups show.
X = [-2.0, 0.0, 1.0, 5.0, 10.0]
Y = [4.0, -1.0, 7.0, 2.5, 9.0]

ALL_INTERPOLATIONS = list(CurveInterpolation)
INTERPOLATING = [m for m in CurveInterpolation if m != CurveInterpolation.NONE]
ALL_BEHAVIORS = list(OutOfRangeBehavior)
NON_REJECT = [b for b in OutOfRangeBehavior if b != OutOfRangeBehavior.REJECT]

OUTSIDE = [-100.0, -2.5, 10.5, 1000.0]
BETWEEN = [-1.0, 0.25, 3.0, 7.5]


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize("interpolation", ALL_INTERPOLATIONS)
@pytest.mark.parametrize("index", range(len(X)))
def test_exact_breakpoint_returns_its_value(interpolation, behavior, index):
    result = reference_curve_lookup(X, Y, interpolation, behavior, X[index])
    assert result == pytest.approx(Y[index])  # value at breakpoint X[index] is Y[index]


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize("query", BETWEEN)
def test_none_interpolation_between_breakpoints_returns_none(behavior, query):
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)
    assert result is None  # NONE and query is not a breakpoint


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize("index", range(len(X)))
@pytest.mark.parametrize("direction", [-np.inf, np.inf])
def test_none_interpolation_requires_exact_breakpoint(behavior, index, direction):
    query = float(np.nextafter(X[index], direction))  # one float step off the breakpoint
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)
    assert result is None  # not an exact breakpoint


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize("query", OUTSIDE)
def test_none_interpolation_outside_curve_returns_none(behavior, query):
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)
    assert result is None  # outside the curve, so not an exact breakpoint


@pytest.mark.parametrize("interpolation", ALL_INTERPOLATIONS)
@pytest.mark.parametrize("query", OUTSIDE)
def test_reject_outside_curve_returns_none(interpolation, query):
    result = reference_curve_lookup(X, Y, interpolation, OutOfRangeBehavior.REJECT, query)
    assert result is None  # query < -2 or query > 10, with REJECT


@pytest.mark.parametrize("behavior", ALL_BEHAVIORS)
@pytest.mark.parametrize("interpolation", INTERPOLATING)
@pytest.mark.parametrize("query", BETWEEN)
def test_interpolating_inside_curve_returns_a_value(interpolation, behavior, query):
    result = reference_curve_lookup(X, Y, interpolation, behavior, query)
    assert result is not None  # inside the curve and interpolation is not NONE
    assert np.isfinite(result)


@pytest.mark.parametrize("interpolation", INTERPOLATING)
@pytest.mark.parametrize("query", BETWEEN)
def test_interpolating_constant_curve_returns_the_constant(interpolation, query):
    result = reference_curve_lookup(
        X, [3.5] * len(X), interpolation, OutOfRangeBehavior.REJECT, query
    )
    assert result == pytest.approx(3.5)  # every breakpoint value is 3.5


@pytest.mark.parametrize("behavior", NON_REJECT)
@pytest.mark.parametrize("interpolation", INTERPOLATING)
@pytest.mark.parametrize("query", OUTSIDE)
def test_non_reject_outside_curve_returns_a_value(interpolation, behavior, query):
    result = reference_curve_lookup(X, Y, interpolation, behavior, query)
    assert result is not None  # neither documented condition for None applies


# NOT SETTLED: the documentation does not define the interpolation modes other than NONE or the out-of-range behaviors other than REJECT, so their numeric results are untested; what value should each one return?
