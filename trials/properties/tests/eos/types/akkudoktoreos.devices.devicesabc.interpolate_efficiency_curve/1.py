import numpy as np
import pytest

from akkudoktoreos.devices.devicesabc import interpolate_efficiency_curve

# Points are (load_fraction, efficiency), in ascending load fraction.
CURVE = [(0.1, 0.80), (0.5, 0.95), (1.0, 0.90)]


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.1, 0.80),  # first point
        (0.5, 0.95),  # middle point
        (1.0, 0.90),  # last point
    ],
)
def test_returns_point_efficiency_at_curve_points(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        # 0.80 + (0.2 - 0.1) / (0.5 - 0.1) * (0.95 - 0.80) = 0.80 + 0.25 * 0.15 = 0.8375
        (0.2, 0.8375),
        # 0.80 + (0.3 - 0.1) / 0.4 * 0.15 = 0.80 + 0.5 * 0.15 = 0.875
        (0.3, 0.875),
        # 0.80 + (0.4 - 0.1) / 0.4 * 0.15 = 0.80 + 0.75 * 0.15 = 0.9125
        (0.4, 0.9125),
        # 0.95 + (0.6 - 0.5) / (1.0 - 0.5) * (0.90 - 0.95) = 0.95 - 0.2 * 0.05 = 0.94
        (0.6, 0.94),
        # 0.95 - (0.75 - 0.5) / 0.5 * 0.05 = 0.95 - 0.5 * 0.05 = 0.925
        (0.75, 0.925),
        # 0.95 - (0.9 - 0.5) / 0.5 * 0.05 = 0.95 - 0.8 * 0.05 = 0.91
        (0.9, 0.91),
    ],
)
def test_interpolates_linearly_between_points(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize("load_fraction", [0.0, 0.05, 0.099])
def test_clamps_below_first_point(load_fraction):
    # Below the first load fraction (0.1): efficiency of the first point = 0.80
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.80)


@pytest.mark.parametrize("load_fraction", [1.001, 1.2, 5.0])
def test_clamps_above_last_point(load_fraction):
    # Above the last load fraction (1.0): efficiency of the last point = 0.90
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.90)


def test_two_point_curve():
    curve = [(0.2, 0.70), (0.8, 0.94)]
    # 0.70 + (0.35 - 0.2) / (0.8 - 0.2) * (0.94 - 0.70) = 0.70 + 0.25 * 0.24 = 0.76
    assert interpolate_efficiency_curve(curve, 0.35) == pytest.approx(0.76)


def test_clamps_to_end_points_not_extrapolated_on_narrow_curve():
    curve = [(0.4, 0.85), (0.6, 0.95)]
    # 0.2 is below 0.4: first efficiency = 0.85
    assert interpolate_efficiency_curve(curve, 0.2) == pytest.approx(0.85)
    # 0.8 is above 0.6: last efficiency = 0.95
    assert interpolate_efficiency_curve(curve, 0.8) == pytest.approx(0.95)


def test_dense_sweep_matches_linear_interpolation():
    loads = np.linspace(0.0, 1.5, 151)
    # Piecewise linear through (0.1, 0.80), (0.5, 0.95), (1.0, 0.90), ends held constant
    expected = np.interp(loads, [0.1, 0.5, 1.0], [0.80, 0.95, 0.90])
    actual = [interpolate_efficiency_curve(CURVE, float(x)) for x in loads]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_does_not_modify_input_curve():
    curve = list(CURVE)
    interpolate_efficiency_curve(curve, 0.3)
    # Interpolating only reads the curve, so it must equal the original points
    assert curve == CURVE
