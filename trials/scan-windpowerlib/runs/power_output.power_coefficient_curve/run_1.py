import numpy as np
import pytest

from windpowerlib.power_output import power_coefficient_curve

CURVE_SPEEDS = np.array([4.0, 10.0, 15.0, 25.0])
CURVE_CP = np.array([0.3, 0.4, 0.2, 0.05])


def test_values_at_curve_points():
    wind_speed = np.array([4.0, 10.0, 15.0, 25.0])
    density = np.array([1.2, 1.2, 1.2, 1.2])

    result = power_coefficient_curve(
        wind_speed, CURVE_SPEEDS, CURVE_CP, 80.0, density
    )

    # P = 1/8 * rho * d^2 * pi * v^3 * cp, with 1/8 * 1.2 * 80^2 = 960
    expected = np.array(
        [
            18432.0 * np.pi,   # 960 * 4^3 * 0.3 = 960 * 64 * 0.3
            384000.0 * np.pi,  # 960 * 10^3 * 0.4 = 960 * 1000 * 0.4
            648000.0 * np.pi,  # 960 * 15^3 * 0.2 = 960 * 3375 * 0.2
            750000.0 * np.pi,  # 960 * 25^3 * 0.05 = 960 * 15625 * 0.05
        ]
    )
    assert np.asarray(result) == pytest.approx(expected, rel=1e-9)


def test_density_applied_per_time_step():
    wind_speed = np.array([10.0, 10.0, 10.0])
    density = np.array([1.0, 1.225, 1.3])

    result = power_coefficient_curve(
        wind_speed, CURVE_SPEEDS, CURVE_CP, 80.0, density
    )

    # 1/8 * 80^2 * 10^3 * 0.4 = 800 * 1000 * 0.4 = 320000
    expected = np.array(
        [
            320000.0 * np.pi,  # 320000 * 1.0
            392000.0 * np.pi,  # 320000 * 1.225
            416000.0 * np.pi,  # 320000 * 1.3
        ]
    )
    assert np.asarray(result) == pytest.approx(expected, rel=1e-9)


def test_other_rotor_diameter():
    result = power_coefficient_curve(
        np.array([8.0]),
        np.array([3.0, 8.0, 20.0]),
        np.array([0.2, 0.45, 0.1]),
        126.0,
        np.array([1.225]),
    )

    # 1/8 * 1.225 * 126^2 * 8^3 * 0.45
    # = 1/8 * 1.225 * 15876 * 512 * 0.45 = 560105.28 (times pi)
    expected = np.array([560105.28 * np.pi])
    assert np.asarray(result) == pytest.approx(expected, rel=1e-9)


def test_wind_speed_cubed_between_points_with_constant_cp():
    result = power_coefficient_curve(
        np.array([10.0]),
        np.array([5.0, 15.0]),
        np.array([0.4, 0.4]),
        80.0,
        np.array([1.2]),
    )

    # cp is 0.4 over the whole segment
    # 1/8 * 1.2 * 80^2 * 10^3 * 0.4 = 384000 (times pi)
    expected = np.array([384000.0 * np.pi])
    assert np.asarray(result) == pytest.approx(expected, rel=1e-9)


def test_zero_power_outside_curve_range():
    wind_speed = np.array([1.0, 3.9, 25.1, 40.0])
    density = np.array([1.2, 1.2, 1.2, 1.2])

    result = power_coefficient_curve(
        wind_speed, CURVE_SPEEDS, CURVE_CP, 80.0, density
    )

    # below 4 m/s or above 25 m/s the documented output is 0 W
    expected = np.zeros(4)
    assert np.asarray(result) == pytest.approx(expected, abs=1e-12)


def test_unsorted_wind_speed_series_keeps_order():
    wind_speed = np.array([15.0, 2.0, 10.0, 30.0, 4.0])
    density = np.array([1.2, 1.2, 1.2, 1.2, 1.2])

    result = power_coefficient_curve(
        wind_speed, CURVE_SPEEDS, CURVE_CP, 80.0, density
    )

    expected = np.array(
        [
            648000.0 * np.pi,  # 960 * 3375 * 0.2
            0.0,               # below curve range
            384000.0 * np.pi,  # 960 * 1000 * 0.4
            0.0,               # above curve range
            18432.0 * np.pi,   # 960 * 64 * 0.3
        ]
    )
    assert np.asarray(result) == pytest.approx(expected, rel=1e-9)


def test_numpy_input_gives_numpy_output():
    result = power_coefficient_curve(
        np.array([10.0, 15.0]),
        CURVE_SPEEDS,
        CURVE_CP,
        80.0,
        np.array([1.2, 1.2]),
    )

    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)

# NOT SETTLED: the value of cp between tabulated wind speeds is not defined; should cp be interpolated linearly in wind speed, or by another method?
