import numpy as np
import pytest

from akkudoktoreos.devices.devicesabc import interpolate_efficiency_curve

# Points are (load_fraction, efficiency), ordered by increasing load fraction.
# Efficiency rises, peaks and falls, and the spacing is uneven.
CURVE = [(0.1, 0.80), (0.2, 0.90), (0.6, 0.96), (1.0, 0.92)]


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.1, 0.80),  # first point
        (0.2, 0.90),  # second point
        (0.6, 0.96),  # third point
        (1.0, 0.92),  # last point
    ],
)
def test_returns_point_efficiency_at_curve_points(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.15, 0.85),  # 0.80 + (0.15-0.1)/(0.2-0.1) * (0.90-0.80) = 0.80 + 0.5*0.10
        (0.4, 0.93),  # 0.90 + (0.4-0.2)/(0.6-0.2) * (0.96-0.90) = 0.90 + 0.5*0.06
        (0.8, 0.94),  # 0.96 + (0.8-0.6)/(1.0-0.6) * (0.92-0.96) = 0.96 - 0.5*0.04
    ],
)
def test_interpolates_midpoints_of_each_segment(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize(
    "load_fraction, expected",
    [
        (0.125, 0.825),  # 0.80 + 0.25*0.10
        (0.3, 0.915),  # 0.90 + (0.1/0.4)*0.06 = 0.90 + 0.25*0.06
        (0.5, 0.945),  # 0.90 + (0.3/0.4)*0.06 = 0.90 + 0.75*0.06
        (0.9, 0.93),  # 0.96 + (0.3/0.4)*(-0.04) = 0.96 - 0.03
    ],
)
def test_interpolates_linearly_away_from_midpoints(load_fraction, expected):
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(expected)


@pytest.mark.parametrize("load_fraction", [0.09, 0.05, 0.001])
def test_clamps_below_first_point(load_fraction):
    # below 0.1, so the first efficiency, 0.80, with no extrapolation
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.80)


@pytest.mark.parametrize("load_fraction", [1.01, 1.5, 10.0])
def test_clamps_above_last_point(load_fraction):
    # above 1.0, so the last efficiency, 0.92, with no extrapolation
    assert interpolate_efficiency_curve(CURVE, load_fraction) == pytest.approx(0.92)


def test_clamps_to_end_points_when_curve_covers_partial_range():
    curve = [(0.25, 0.70), (0.75, 0.90)]
    assert interpolate_efficiency_curve(curve, 0.1) == pytest.approx(0.70)  # first point
    assert interpolate_efficiency_curve(curve, 0.9) == pytest.approx(0.90)  # last point


def test_two_point_curve():
    curve = [(0.2, 0.60), (1.0, 1.00)]
    # 0.60 + (0.4-0.2)/(1.0-0.2) * (1.00-0.60) = 0.60 + 0.25*0.40 = 0.70
    assert interpolate_efficiency_curve(curve, 0.4) == pytest.approx(0.70)


def test_flat_curve_is_constant():
    curve = [(0.1, 0.95), (0.5, 0.95), (1.0, 0.95)]
    for load_fraction in np.linspace(0.05, 1.2, 24):
        # every point has efficiency 0.95
        result = interpolate_efficiency_curve(curve, float(load_fraction))
        assert result == pytest.approx(0.95)


def test_returns_float():
    assert isinstance(interpolate_efficiency_curve(CURVE, 0.4), float)
