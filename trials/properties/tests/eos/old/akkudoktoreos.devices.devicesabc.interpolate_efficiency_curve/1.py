import numpy as np
import pytest

from akkudoktoreos.devices.devicesabc import interpolate_efficiency_curve

# Points are (load_fraction, efficiency).
CURVE = [(0.1, 0.80), (0.5, 0.96), (1.0, 0.91)]


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.1, 0.80),  # first point
        (0.5, 0.96),  # middle point
        (1.0, 0.91),  # last point
    ],
)
def test_returns_efficiency_at_curve_points(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.2, 0.84),  # 0.80 + (0.2-0.1)/(0.5-0.1) * (0.96-0.80) = 0.80 + 0.25*0.16
        (0.3, 0.88),  # 0.80 + (0.3-0.1)/0.4 * 0.16 = 0.80 + 0.5*0.16
        (0.4, 0.92),  # 0.80 + (0.4-0.1)/0.4 * 0.16 = 0.80 + 0.75*0.16
        (0.6, 0.95),  # 0.96 + (0.6-0.5)/(1.0-0.5) * (0.91-0.96) = 0.96 - 0.2*0.05
        (0.75, 0.935),  # 0.96 - (0.75-0.5)/0.5 * 0.05 = 0.96 - 0.5*0.05
        (0.9, 0.92),  # 0.96 - (0.9-0.5)/0.5 * 0.05 = 0.96 - 0.8*0.05
    ],
)
def test_interpolates_linearly_between_points(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize("load_fraction", [0.0, 0.01, 0.05, 0.099])
def test_clamps_below_first_point(load_fraction):
    # Below 0.1, so the efficiency of the first point: 0.80
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.80)


@pytest.mark.parametrize("load_fraction", [1.001, 1.2, 2.0, 100.0])
def test_clamps_above_last_point(load_fraction):
    # Above 1.0, so the efficiency of the last point: 0.91
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.91)


def test_two_point_curve():
    curve = [(0.2, 0.70), (0.8, 0.90)]
    # 0.70 + (0.35-0.2)/(0.8-0.2) * (0.90-0.70) = 0.70 + 0.25*0.20 = 0.75
    assert interpolate_efficiency_curve(curve, 0.35) == pytest.approx(0.75)


def test_clamps_to_end_points_that_do_not_span_zero_to_one():
    curve = [(0.2, 0.70), (0.8, 0.90)]
    # Outside [0.2, 0.8], the end efficiencies apply without extrapolation
    assert interpolate_efficiency_curve(curve, 0.1) == pytest.approx(0.70)
    assert interpolate_efficiency_curve(curve, 0.9) == pytest.approx(0.90)


def test_matches_piecewise_linear_reference_over_sweep():
    curve = [(0.05, 0.60), (0.1, 0.78), (0.3, 0.94), (0.7, 0.97), (1.0, 0.95)]
    x = [point[0] for point in curve]
    y = [point[1] for point in curve]
    for load_fraction in np.linspace(0.0, 1.3, 131):
        # np.interp is linear between points and holds the end values outside them
        expected = np.interp(load_fraction, x, y)
        result = interpolate_efficiency_curve(curve, float(load_fraction))
        assert result == pytest.approx(expected)


def test_does_not_modify_curve():
    curve = list(CURVE)
    interpolate_efficiency_curve(curve, 0.3)
    assert curve == CURVE
