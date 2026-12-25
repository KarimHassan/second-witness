import numpy as np
import pytest

from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    reference_curve_lookup,
)

X = [0.0, 10.0, 30.0]
Y = [5.0, 25.0, 15.0]


def _member(enum_cls, name):
    """Return the named enum member, or skip if the enum does not define it."""
    if name not in enum_cls.__members__:
        pytest.skip(f"{enum_cls.__name__} has no member {name}")
    return enum_cls[name]


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize(
    "query, expected",
    [
        (0.0, 5.0),  # first breakpoint -> y[0] = 5
        (10.0, 25.0),  # middle breakpoint -> y[1] = 25
        (30.0, 15.0),  # last breakpoint -> y[2] = 15
    ],
)
def test_exact_breakpoint_returns_its_value(interpolation, behavior, query, expected):
    # Holds for any interpolation: a curve takes its own value at a breakpoint.
    # The end breakpoints are part of the curve, so REJECT does not apply.
    result = reference_curve_lookup(X, Y, interpolation, behavior, query)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize("query", [0.5, 5.0, 9.99, 20.0, 29.0])
def test_none_interpolation_between_breakpoints_returns_none(behavior, query):
    # NONE and query is not an exact breakpoint -> None
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)
    assert result is None


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize("query", [-100.0, -1.0, 31.0, 1000.0])
def test_reject_outside_range_returns_none(interpolation, query):
    # query < x[0] = 0 or query > x[-1] = 30, with REJECT -> None
    result = reference_curve_lookup(X, Y, interpolation, OutOfRangeBehavior.REJECT, query)
    assert result is None


@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize(
    "query, expected",
    [
        (5.0, 15.0),  # 5 + (25 - 5) * (5 - 0) / 10 = 15
        (2.5, 10.0),  # 5 + 20 * 2.5 / 10 = 10
        (15.0, 22.5),  # 25 + (15 - 25) * (15 - 10) / 20 = 22.5
        (25.0, 17.5),  # 25 - 10 * 15 / 20 = 17.5
    ],
)
def test_linear_interpolation_inside_range(behavior, query, expected):
    linear = _member(CurveInterpolation, "LINEAR")
    result = reference_curve_lookup(X, Y, linear, behavior, query)
    assert result == pytest.approx(expected)


def test_linear_interpolation_with_negative_and_uneven_breakpoints():
    linear = _member(CurveInterpolation, "LINEAR")
    result = reference_curve_lookup(
        [-4.0, 1.0, 2.0], [8.0, -2.0, 6.0], linear, OutOfRangeBehavior.REJECT, -1.0
    )
    # 8 + (-2 - 8) * (-1 - (-4)) / (1 - (-4)) = 8 - 10 * 3 / 5 = 2
    assert result == pytest.approx(2.0)


def test_linear_interpolation_matches_numpy_interp():
    linear = _member(CurveInterpolation, "LINEAR")
    for query in np.linspace(0.0, 30.0, 61):
        result = reference_curve_lookup(X, Y, linear, OutOfRangeBehavior.REJECT, float(query))
        # piecewise linear value through (0,5), (10,25), (30,15)
        assert result == pytest.approx(float(np.interp(query, X, Y)))


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize(
    "query, expected",
    [
        (-7.0, 5.0),  # below x[0] -> clamped to y[0] = 5
        (45.0, 15.0),  # above x[-1] -> clamped to y[-1] = 15
    ],
)
def test_clamp_outside_range_returns_end_value(interpolation, query, expected):
    if interpolation == CurveInterpolation.NONE:
        pytest.skip("NONE with a non-breakpoint query outside the range is not defined here")
    clamp = _member(OutOfRangeBehavior, "CLAMP")
    result = reference_curve_lookup(X, Y, interpolation, clamp, query)
    assert result == pytest.approx(expected)


# NOT SETTLED: apart from NONE and REJECT, the interpolation and out-of-range options are not defined; what value does each one return?
# NOT SETTLED: whether an "exact breakpoint" allows floating-point tolerance is unstated; should a query of 0.1 + 0.2 match a breakpoint of 0.3 under NONE?
