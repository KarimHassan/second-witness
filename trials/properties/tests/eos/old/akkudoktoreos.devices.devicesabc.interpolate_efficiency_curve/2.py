import numpy as np
import pytest

from akkudoktoreos.devices.devicesabc import interpolate_efficiency_curve

CURVE = [(0.1, 0.80), (0.5, 0.96), (1.0, 0.90)]


def test_returns_efficiency_at_first_point():
    # first point (0.1, 0.80)
    assert interpolate_efficiency_curve(CURVE, 0.1) == pytest.approx(0.80)


def test_returns_efficiency_at_interior_point():
    # interior point (0.5, 0.96)
    assert interpolate_efficiency_curve(CURVE, 0.5) == pytest.approx(0.96)


def test_returns_efficiency_at_last_point():
    # last point (1.0, 0.90)
    assert interpolate_efficiency_curve(CURVE, 1.0) == pytest.approx(0.90)


def test_midpoint_of_rising_segment():
    # 0.80 + (0.3 - 0.1) / (0.5 - 0.1) * (0.96 - 0.80) = 0.80 + 0.5 * 0.16 = 0.88
    assert interpolate_efficiency_curve(CURVE, 0.3) == pytest.approx(0.88)


def test_off_centre_in_rising_segment():
    # 0.80 + (0.2 - 0.1) / 0.4 * 0.16 = 0.80 + 0.25 * 0.16 = 0.84
    assert interpolate_efficiency_curve(CURVE, 0.2) == pytest.approx(0.84)


def test_off_centre_in_falling_segment():
    # 0.96 + (0.9 - 0.5) / (1.0 - 0.5) * (0.90 - 0.96) = 0.96 - 0.8 * 0.06 = 0.912
    assert interpolate_efficiency_curve(CURVE, 0.9) == pytest.approx(0.912)


def test_below_first_point_is_clamped():
    # 0.05 < 0.1, so the first efficiency 0.80 applies (no extrapolation to 0.78)
    assert interpolate_efficiency_curve(CURVE, 0.05) == pytest.approx(0.80)


def test_above_last_point_is_clamped():
    # 1.2 > 1.0, so the last efficiency 0.90 applies (no extrapolation to 0.876)
    assert interpolate_efficiency_curve(CURVE, 1.2) == pytest.approx(0.90)


def test_two_point_curve():
    # 0.70 + (0.4 - 0.2) / (1.0 - 0.2) * (0.90 - 0.70) = 0.70 + 0.25 * 0.20 = 0.75
    curve = [(0.2, 0.70), (1.0, 0.90)]
    assert interpolate_efficiency_curve(curve, 0.4) == pytest.approx(0.75)


def test_unevenly_spaced_points_use_bracketing_segment():
    # segment (0.2, 0.90)-(0.8, 0.96):
    # 0.90 + (0.4 - 0.2) / 0.6 * 0.06 = 0.90 + 0.02 = 0.92
    curve = [(0.1, 0.70), (0.2, 0.90), (0.8, 0.96), (1.0, 0.94)]
    assert interpolate_efficiency_curve(curve, 0.4) == pytest.approx(0.92)


def test_sweep_matches_piecewise_linear_interpolation():
    # np.interp is linear between points and holds the end values outside them
    loads = [0.1, 0.5, 1.0]
    efficiencies = [0.80, 0.96, 0.90]
    for load in np.linspace(0.01, 1.5, 150):
        expected = np.interp(load, loads, efficiencies)
        assert interpolate_efficiency_curve(CURVE, float(load)) == pytest.approx(expected)
