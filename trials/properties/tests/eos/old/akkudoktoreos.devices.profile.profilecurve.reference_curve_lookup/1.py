import numpy as np
import pytest

from akkudoktoreos.devices.profile.profilecurve import (
    CurveInterpolation,
    OutOfRangeBehavior,
    reference_curve_lookup,
)

X = [1.0, 2.0, 4.0, 8.0]
Y = [10.0, -5.0, 7.5, 3.0]


@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize(
    "query, expected",
    [
        (1.0, 10.0),  # x[0] -> y[0] = 10.0
        (2.0, -5.0),  # x[1] -> y[1] = -5.0
        (4.0, 7.5),  # x[2] -> y[2] = 7.5
        (8.0, 3.0),  # x[3] -> y[3] = 3.0
    ],
)
def test_exact_breakpoint_returns_its_value(interpolation, behavior, query, expected):
    result = reference_curve_lookup(X, Y, interpolation, behavior, query)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize("query", [1.5, 3.0, 7.999])
def test_none_interpolation_between_breakpoints_returns_none(behavior, query):
    # query is not an exact breakpoint -> None
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)

    assert result is None


@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize("query", [-100.0, 0.5, 9.0, 100.0])
def test_none_interpolation_outside_curve_returns_none(behavior, query):
    # a query outside [1, 8] is not an exact breakpoint -> None
    result = reference_curve_lookup(X, Y, CurveInterpolation.NONE, behavior, query)

    assert result is None


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
@pytest.mark.parametrize("query", [-100.0, 0.999, 8.001, 100.0])
def test_reject_outside_curve_returns_none(interpolation, query):
    # query < x[0] = 1 or query > x[-1] = 8, with REJECT -> None
    result = reference_curve_lookup(X, Y, interpolation, OutOfRangeBehavior.REJECT, query)

    assert result is None


@pytest.mark.parametrize("behavior", list(OutOfRangeBehavior))
@pytest.mark.parametrize(
    "interpolation",
    [member for member in CurveInterpolation if member is not CurveInterpolation.NONE],
)
@pytest.mark.parametrize("query", [1.5, 3.0, 6.0])
def test_interpolating_inside_curve_returns_a_value(interpolation, behavior, query):
    # inside [1, 8] and interpolation is not NONE -> neither None condition applies
    result = reference_curve_lookup(X, Y, interpolation, behavior, query)

    assert result is not None
    assert np.isfinite(result)


@pytest.mark.parametrize("interpolation", list(CurveInterpolation))
def test_numpy_breakpoints_are_accepted(interpolation):
    x = np.array([-3.0, 0.5, 2.0])
    y = np.array([4.0, 6.0, -1.0])

    result = reference_curve_lookup(
        x.tolist(), y.tolist(), interpolation, OutOfRangeBehavior.REJECT, float(x[1])
    )

    assert result == pytest.approx(6.0)  # x[1] = 0.5 -> y[1] = 6.0


# NOT SETTLED: the interpolation modes other than NONE are not named or defined; which modes exist, and what formula does each use between breakpoints?
# NOT SETTLED: the out-of-range behaviors other than REJECT are not named or defined; what value should each return below the first and above the last breakpoint?
