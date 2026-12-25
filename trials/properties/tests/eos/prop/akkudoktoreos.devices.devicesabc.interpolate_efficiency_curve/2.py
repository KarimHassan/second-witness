import numpy as np
import pytest

from akkudoktoreos.devices.devicesabc import interpolate_efficiency_curve

CURVE = [(0.1, 0.80), (0.5, 0.96), (1.0, 0.90)]


@pytest.mark.parametrize(
    "load, expected",
    [
        (0.1, 0.80),  # first point
        (0.5, 0.96),  # middle point
        (1.0, 0.90),  # last point
    ],
)
def test_returns_point_efficiency_at_curve_points(load, expected):
    assert interpolate_efficiency_curve(CURVE, load) == pytest.approx(expected)


@pytest.mark.parametrize(
    "load, expected",
    [
        (0.3, 0.88),  # 0.80 + (0.3-0.1)/(0.5-0.1) * (0.96-0.80) = 0.80 + 0.5*0.16
        (0.2, 0.84),  # 0.80 + (0.2-0.1)/0.4 * 0.16 = 0.80 + 0.25*0.16
        (0.4, 0.92),  # 0.80 + (0.4-0.1)/0.4 * 0.16 = 0.80 + 0.75*0.16
        (0.75, 0.93),  # 0.96 + (0.75-0.5)/(1.0-0.5) * (0.90-0.96) = 0.96 - 0.5*0.06
        (0.9, 0.912),  # 0.96 + (0.9-0.5)/0.5 * (-0.06) = 0.96 - 0.8*0.06
    ],
)
def test_interpolates_linearly_between_points(load, expected):
    assert interpolate_efficiency_curve(CURVE, load) == pytest.approx(expected)


@pytest.mark.parametrize("load", [0.0, 0.05, 0.0999])
def test_clamps_below_first_point(load):
    # below the first load fraction 0.1, so the first efficiency 0.80
    assert interpolate_efficiency_curve(CURVE, load) == pytest.approx(0.80)


@pytest.mark.parametrize("load", [1.001, 1.2, 5.0])
def test_clamps_above_last_point(load):
    # above the last load fraction 1.0, so the last efficiency 0.90
    assert interpolate_efficiency_curve(CURVE, load) == pytest.approx(0.90)


def test_two_point_curve_interpolation():
    curve = [(0.2, 0.70), (0.8, 0.94)]
    # 0.70 + (0.35-0.2)/(0.8-0.2) * (0.94-0.70) = 0.70 + 0.25*0.24 = 0.76
    assert interpolate_efficiency_curve(curve, 0.35) == pytest.approx(0.76)


def test_flat_curve_is_constant():
    curve = [(0.1, 0.9), (0.6, 0.9), (1.0, 0.9)]
    for load in np.linspace(0.0, 1.5, 16):
        # every point has efficiency 0.9, so interpolation and clamping give 0.9
        assert interpolate_efficiency_curve(curve, float(load)) == pytest.approx(0.9)


def test_matches_numpy_linear_interpolation_over_dense_grid():
    curve = [(0.05, 0.50), (0.1, 0.75), (0.25, 0.90), (0.5, 0.97), (0.75, 0.96), (1.0, 0.94)]
    xs = [p[0] for p in curve]
    ys = [p[1] for p in curve]
    for load in np.linspace(0.0, 1.3, 131):
        # np.interp is piecewise linear and clamps to the end values
        expected = float(np.interp(load, xs, ys))
        assert interpolate_efficiency_curve(curve, float(load)) == pytest.approx(expected)


def test_does_not_modify_curve():
    curve = list(CURVE)
    interpolate_efficiency_curve(curve, 0.3)
    assert curve == CURVE
