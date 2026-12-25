import numpy as np
import pytest

from akkudoktoreos.devices.devicesabc import interpolate_efficiency_curve

CURVE = [(0.1, 0.80), (0.5, 0.96), (1.0, 0.92)]


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.1, 0.80),  # first point
        (0.5, 0.96),  # middle point
        (1.0, 0.92),  # last point
    ],
)
def test_returns_efficiency_at_curve_points(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.2, 0.84),  # 0.80 + (0.2-0.1)/(0.5-0.1) * (0.96-0.80) = 0.80 + 0.25*0.16
        (0.3, 0.88),  # 0.80 + 0.5*0.16
        (0.4, 0.92),  # 0.80 + 0.75*0.16
        (0.6, 0.952),  # 0.96 + (0.6-0.5)/(1.0-0.5) * (0.92-0.96) = 0.96 - 0.2*0.04
        (0.75, 0.94),  # 0.96 - 0.5*0.04
        (0.9, 0.928),  # 0.96 - 0.8*0.04
    ],
)
def test_interpolates_linearly_between_points(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize("load_fraction", [0.0, 0.01, 0.05, 0.099])
def test_clamps_below_first_point(load_fraction):
    # below 0.1 the efficiency of the first point applies: 0.80
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.80)


@pytest.mark.parametrize("load_fraction", [1.001, 1.2, 2.0, 10.0])
def test_clamps_above_last_point(load_fraction):
    # above 1.0 the efficiency of the last point applies: 0.92
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.92)


def test_clamps_to_end_points_not_to_rated_load():
    curve = [(0.2, 0.70), (0.8, 0.90)]
    # 0.1 is below the first point: 0.70
    assert interpolate_efficiency_curve(curve, 0.1) == pytest.approx(0.70)
    # 1.0 is above the last point: 0.90
    assert interpolate_efficiency_curve(curve, 1.0) == pytest.approx(0.90)


def test_two_point_curve_midpoint():
    curve = [(0.0, 0.50), (1.0, 0.90)]
    # 0.50 + 0.5 * (0.90-0.50) = 0.70
    assert interpolate_efficiency_curve(curve, 0.5) == pytest.approx(0.70)


def test_unevenly_spaced_points_use_the_enclosing_segment():
    curve = [(0.05, 0.60), (0.1, 0.80), (0.3, 0.90), (1.0, 0.97)]
    # 0.60 + (0.075-0.05)/0.05 * 0.20 = 0.70
    assert interpolate_efficiency_curve(curve, 0.075) == pytest.approx(0.70)
    # 0.80 + (0.2-0.1)/0.2 * 0.10 = 0.85
    assert interpolate_efficiency_curve(curve, 0.2) == pytest.approx(0.85)
    # 0.90 + (0.65-0.3)/0.7 * 0.07 = 0.935
    assert interpolate_efficiency_curve(curve, 0.65) == pytest.approx(0.935)


def test_flat_curve_is_constant():
    curve = [(0.1, 0.95), (0.5, 0.95), (1.0, 0.95)]
    for load_fraction in np.linspace(0.0, 1.5, 16):
        # every point has efficiency 0.95, so every interpolation is 0.95
        assert interpolate_efficiency_curve(curve, float(load_fraction)) == pytest.approx(0.95)


def test_matches_numpy_linear_interpolation_over_range():
    x = [point[0] for point in CURVE]
    y = [point[1] for point in CURVE]
    for load_fraction in np.linspace(0.0, 1.5, 151):
        # np.interp is linear between points and holds the end values outside them
        expected = float(np.interp(load_fraction, x, y))
        result = interpolate_efficiency_curve(CURVE, float(load_fraction))
        assert result == pytest.approx(expected)


def test_returns_finite_float():
    result = interpolate_efficiency_curve(CURVE, 0.3)
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_does_not_modify_curve():
    curve = list(CURVE)
    interpolate_efficiency_curve(curve, 0.3)
    assert curve == CURVE
