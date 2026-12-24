import numpy as np
import pytest

from windpowerlib.power_output import power_coefficient_curve

# P = 1/8 * rho * d^2 * pi * v^3 * cp(v)
# This equals 1/2 * rho * (pi * d^2 / 4) * v^3 * cp(v).

CURVE_V = np.array([5.0, 10.0, 15.0])
CURVE_CP = np.array([0.4, 0.5, 0.2])


def run(wind_speed, density, diameter=10.0, curve_v=CURVE_V, curve_cp=CURVE_CP):
    return np.asarray(
        power_coefficient_curve(
            np.asarray(wind_speed, dtype=float),
            curve_v,
            curve_cp,
            diameter,
            np.asarray(density, dtype=float),
        ),
        dtype=float,
    )


def test_power_at_curve_points():
    result = run([5.0, 10.0, 15.0], [1.2, 1.2, 1.2])
    expected = [
        750.0 * np.pi,  # 1/8*1.2*10^2*pi * 5^3*0.4 = 15*pi*50
        7500.0 * np.pi,  # 15*pi * 10^3*0.5 = 15*pi*500
        10125.0 * np.pi,  # 15*pi * 15^3*0.2 = 15*pi*675
    ]
    assert result == pytest.approx(expected, rel=1e-9)


def test_density_is_applied_element_wise():
    result = run([10.0, 10.0, 10.0], [1.0, 1.2, 1.4])
    expected = [
        6250.0 * np.pi,  # 1/8*1.0*100*pi*1000*0.5
        7500.0 * np.pi,  # 1/8*1.2*100*pi*1000*0.5
        8750.0 * np.pi,  # 1/8*1.4*100*pi*1000*0.5
    ]
    assert result == pytest.approx(expected, rel=1e-9)


def test_power_scales_with_diameter_squared():
    result = run([10.0], [1.2], diameter=80.0)
    # 1/8*1.2*80^2*pi*10^3*0.5 = 960*pi*500 = 480000*pi
    assert result == pytest.approx([480000.0 * np.pi], rel=1e-9)


def test_cubic_wind_speed_between_points_with_constant_cp():
    result = run(
        [6.0, 8.0, 12.0],
        [1.2, 1.2, 1.2],
        curve_cp=np.array([0.4, 0.4, 0.4]),
    )
    expected = [
        1296.0 * np.pi,  # 15*pi * 6^3*0.4 = 15*pi*86.4
        3072.0 * np.pi,  # 15*pi * 8^3*0.4 = 15*pi*204.8
        10368.0 * np.pi,  # 15*pi * 12^3*0.4 = 15*pi*691.2
    ]
    assert result == pytest.approx(expected, rel=1e-9)


def test_zero_below_minimum_curve_wind_speed():
    result = run([1.0, 4.9], [1.2, 1.2])
    # below the minimum of 5 m/s the documented output is 0 W
    assert result == pytest.approx([0.0, 0.0], abs=1e-12)


def test_zero_above_maximum_curve_wind_speed():
    result = run([15.1, 30.0], [1.2, 1.2])
    # above the maximum of 15 m/s the documented output is 0 W
    assert result == pytest.approx([0.0, 0.0], abs=1e-12)


def test_unsorted_wind_speeds_keep_their_order():
    result = run([15.0, 2.0, 5.0], [1.2, 1.2, 1.2])
    expected = [
        10125.0 * np.pi,  # 15*pi * 15^3*0.2
        0.0,  # below curve range
        750.0 * np.pi,  # 15*pi * 5^3*0.4
    ]
    assert result == pytest.approx(expected, rel=1e-9)


def test_numpy_input_returns_numpy_array_of_same_shape():
    result = power_coefficient_curve(
        np.array([5.0, 10.0]),
        CURVE_V,
        CURVE_CP,
        10.0,
        np.array([1.2, 1.2]),
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)


# NOT SETTLED: the documentation does not say how cp is obtained between curve points; should cp be interpolated linearly over wind speed, or by another method?
