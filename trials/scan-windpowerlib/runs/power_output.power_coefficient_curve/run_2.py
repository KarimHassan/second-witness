import numpy as np
import pytest

from windpowerlib.power_output import power_coefficient_curve

CURVE_WIND_SPEEDS = np.array([3.0, 5.0, 10.0, 25.0])
CURVE_CP = np.array([0.1, 0.4, 0.45, 0.05])


def _power(wind_speed, density, rotor_diameter=80.0):
    return power_coefficient_curve(
        wind_speed=np.array(wind_speed, dtype=float),
        power_coefficient_curve_wind_speeds=CURVE_WIND_SPEEDS.copy(),
        power_coefficient_curve_values=CURVE_CP.copy(),
        rotor_diameter=rotor_diameter,
        density=np.array(density, dtype=float),
    )


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        # 1/8 * 1.2 * 80^2 * pi * 3^3 * 0.1 = 960 * 27 * 0.1 * pi = 2592 pi
        (3.0, 2592.0 * np.pi),
        # 960 * 5^3 * 0.4 * pi = 48000 pi
        (5.0, 48000.0 * np.pi),
        # 960 * 10^3 * 0.45 * pi = 432000 pi
        (10.0, 432000.0 * np.pi),
        # 960 * 25^3 * 0.05 * pi = 750000 pi
        (25.0, 750000.0 * np.pi),
    ],
)
def test_power_at_tabulated_wind_speeds(wind_speed, expected):
    result = _power([wind_speed], [1.2])
    np.testing.assert_allclose(result, [expected], rtol=1e-10)


def test_power_is_zero_below_minimum_curve_wind_speed():
    result = _power([0.5, 2.0, 2.9], [1.2, 1.2, 1.2])
    # below 3 m/s the documented output is 0 W
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-12)


def test_power_is_zero_above_maximum_curve_wind_speed():
    result = _power([25.1, 30.0, 60.0], [1.2, 1.2, 1.2])
    # above 25 m/s the documented output is 0 W
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-12)


def test_density_is_applied_element_wise():
    result = _power([5.0, 5.0, 5.0], [1.2, 1.0, 1.3])
    expected = [
        48000.0 * np.pi,  # 1/8 * 1.2 * 6400 * 125 * 0.4 * pi
        40000.0 * np.pi,  # 1/8 * 1.0 * 6400 * 125 * 0.4 * pi
        52000.0 * np.pi,  # 1/8 * 1.3 * 6400 * 125 * 0.4 * pi
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_power_scales_with_square_of_rotor_diameter():
    result = _power([5.0], [1.2], rotor_diameter=40.0)
    # 1/8 * 1.2 * 40^2 * pi * 5^3 * 0.4 = 12000 pi
    np.testing.assert_allclose(result, [12000.0 * np.pi], rtol=1e-10)


def test_unsorted_wind_speed_series_keeps_input_order():
    result = _power([10.0, 1.0, 5.0, 30.0, 3.0], [1.2] * 5)
    expected = [
        432000.0 * np.pi,  # 960 * 1000 * 0.45 * pi
        0.0,  # below curve
        48000.0 * np.pi,  # 960 * 125 * 0.4 * pi
        0.0,  # above curve
        2592.0 * np.pi,  # 960 * 27 * 0.1 * pi
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)


def test_numpy_input_returns_numpy_array_of_same_shape():
    result = _power([3.0, 5.0, 10.0], [1.2, 1.2, 1.2])
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)


# NOT SETTLED: the value of cp between tabulated wind speeds is not defined; should cp be linearly interpolated, or should another method (e.g. interpolating power, or a spline) be used?
