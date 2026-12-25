import pytest

from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    reference_curve_lookup,
)

X = [1.0, 2.0, 4.0, 8.0]
Y = [10.0, 30.0, 20.0, -4.0]

VALUE_INTERPOLATIONS = [m for m in CurveInterpolation if m != CurveInterpolation.NONE]
VALUE_BEHAVIORS = [m for m in OutOfRangeBehavior if m != OutOfRangeBehavior.REJECT]


def _member(enum_cls, name):
    if name not in enum_cls.__members__:
        pytest.skip(f"{enum_cls.__name__} has no member {name}")
    return enum_cls[name]


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize("index", range(len(X)))
def test_exact_breakpoint_returns_its_value(interpolation, behavior, index):
    result = reference_curve_lookup(X, Y, interpolation, behavior, X[index])
    # y is the value at each breakpoint: expected Y[index]
    assert result == pytest.approx(Y[index])


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize("query", [-100.0, 0.5, 8.5, 100.0])
def test_reject_outside_curve_returns_none(interpolation, query):
    # query < 1 or query > 8, behavior REJECT: expected None
    result = reference_curve_lookup(X, Y, interpolation, OutOfRangeBehavior.REJECT, query)
    assert result is None


@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize("query", [0.5, 1.5, 3.0, 7.999, 9.0])
def test_none_interpolation_off_breakpoint_returns_none(behavior, query):
    # query is not one of 1, 2, 4, 8: expected None
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)
    assert result is None


@pytest.mark.parametrize("interpolation", VALUE_INTERPOLATIONS)
@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize("query", [1.5, 3.0, 6.0])
def test_constant_curve_interior_returns_constant(interpolation, behavior, query):
    # Every breakpoint value is 7, so any interpolation between them gives 7
    result = reference_curve_lookup(X, [7.0] * 4, interpolation, behavior, query)
    assert result == pytest.approx(7.0)


@pytest.mark.parametrize("interpolation", VALUE_INTERPOLATIONS)
@pytest.mark.parametrize("behavior", VALUE_BEHAVIORS)
@pytest.mark.parametrize("query", [0.0, 10.0])
def test_non_reject_outside_curve_returns_value(interpolation, behavior, query):
    # Neither documented condition for None applies: expected a value
    result = reference_curve_lookup(X, Y, interpolation, behavior, query)
    assert result is not None


@pytest.mark.parametrize(
    "query, expected",
    [
        (1.5, 20.0),  # 10 + (1.5-1)/(2-1) * (30-10) = 10 + 10
        (1.25, 15.0),  # 10 + 0.25 * 20 = 15
        (3.0, 25.0),  # 30 + (3-2)/(4-2) * (20-30) = 30 - 5
        (5.0, 14.0),  # 20 + (5-4)/(8-4) * (-4-20) = 20 - 6
        (7.0, 2.0),  # 20 + 0.75 * (-24) = 2
    ],
)
def test_linear_interpolation(query, expected):
    linear = _member(CurveInterpolation, "LINEAR")
    result = reference_curve_lookup(X, Y, linear, OutOfRangeBehavior.REJECT, query)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("interpolation", VALUE_INTERPOLATIONS)
@pytest.mark.parametrize(
    "query, expected",
    [
        (-5.0, 10.0),  # below first breakpoint: clamp to Y[0] = 10
        (0.999, 10.0),  # below first breakpoint: clamp to Y[0] = 10
        (8.001, -4.0),  # above last breakpoint: clamp to Y[-1] = -4
        (50.0, -4.0),  # above last breakpoint: clamp to Y[-1] = -4
    ],
)
def test_clamp_outside_curve_returns_end_value(interpolation, query, expected):
    clamp = _member(OutOfRangeBehavior, "CLAMP")
    result = reference_curve_lookup(X, Y, interpolation, clamp, query)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("interpolation", VALUE_INTERPOLATIONS)
@pytest.mark.parametrize("query", [-5.0, 50.0])
def test_zero_behavior_outside_curve_returns_zero(interpolation, query):
    zero = _member(OutOfRangeBehavior, "ZERO")
    result = reference_curve_lookup(X, Y, interpolation, zero, query)
    # outside the curve with ZERO behavior: expected 0
    assert result == pytest.approx(0.0)


# NOT SETTLED: the documentation does not list or define the interpolation modes other than NONE or the out-of-range behaviors other than REJECT; what value does each one return (for steps, which neighbor; for extrapolation, which slope)?
