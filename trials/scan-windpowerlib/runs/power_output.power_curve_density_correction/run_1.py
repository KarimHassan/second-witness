import numpy as np
import pytest

from windpowerlib.power_output import power_curve_density_correction

RHO_0 = 1.225

CURVE_V = np.array([3.0, 5.0, 7.0, 9.0, 10.0, 11.0, 14.0, 20.0, 25.0])
CURVE_P = np.array(
    [10.0, 100.0, 300.0, 700.0, 1000.0, 1300.0, 1900.0, 2000.0, 2050.0]
)


def _run(wind_speed, density, curve_v=CURVE_V, curve_p=CURVE_P):
    return np.asarray(
        power_curve_density_correction(
            np.asarray(wind_speed, dtype=float),
            curve_v,
            curve_p,
            np.asarray(density, dtype=float),
        ),
        dtype=float,
    )


def test_standard_density_leaves_curve_unchanged():
    # rho_0 / rho = 1.225 / 1.225 = 1, so v_site = v_std for every exponent
    result = _run([5.0, 7.0, 9.0, 10.0, 11.0, 14.0, 20.0], [RHO_0] * 7)
    assert result == pytest.approx(
        [100.0, 300.0, 700.0, 1000.0, 1300.0, 1900.0, 2000.0]
    )


def test_low_density_low_wind_speeds_use_exponent_one_third():
    wind_speed = [
        5.34993,  # 5 * 1.225**(1/3) = 5 * 1.069987
        7.48991,  # 7 * 1.225**(1/3) = 7 * 1.069987
    ]
    result = _run(wind_speed, [1.0, 1.0])
    assert result == pytest.approx([100.0, 300.0], rel=1e-4)


def test_low_density_transition_range_uses_linear_exponent():
    wind_speed = [
        9.82732,  # p = 9/15 - 1/6 = 0.433333; 9 * 1.225**p = 9 * 1.091924
        11.06797,  # p = 10/15 - 1/6 = 0.5; 10 * 1.225**p = 10 * 1.106797
        12.34060,  # p = 11/15 - 1/6 = 0.566667; 11 * 1.225**p = 11 * 1.121873
    ]
    result = _run(wind_speed, [1.0] * 3)
    assert result == pytest.approx([700.0, 1000.0, 1300.0], rel=1e-4)


def test_low_density_high_wind_speeds_use_exponent_two_thirds():
    wind_speed = [
        16.02821,  # 14 * 1.225**(2/3) = 14 * 1.144872
        22.89744,  # 20 * 1.225**(2/3) = 20 * 1.144872
    ]
    result = _run(wind_speed, [1.0, 1.0])
    assert result == pytest.approx([1900.0, 2000.0], rel=1e-4)


def test_high_density_shifts_curve_to_lower_wind_speeds():
    # rho_0 / rho = 1.225 / 1.3 = 0.942308
    wind_speed = [
        4.90193,  # 5 * 0.942308**(1/3) = 5 * 0.980387
        9.70725,  # 10 * 0.942308**(1/2) = 10 * 0.970725
        13.45621,  # 14 * 0.942308**(2/3) = 14 * 0.961158
    ]
    result = _run(wind_speed, [1.3] * 3)
    assert result == pytest.approx([100.0, 1000.0, 1900.0], rel=1e-4)


def test_each_time_step_uses_its_own_density():
    wind_speed = [
        11.06797,  # rho = 1.0: 10 * (1.225/1.0)**0.5 = 11.06797
        10.0,  # rho = 1.225: 10 * 1 = 10
        9.70725,  # rho = 1.3: 10 * (1.225/1.3)**0.5 = 9.70725
    ]
    result = _run(wind_speed, [1.0, RHO_0, 1.3])
    # all three correspond to the v_std = 10 point, P = 1000
    assert result == pytest.approx([1000.0, 1000.0, 1000.0], rel=1e-4)


def test_flat_part_of_curve_returns_rated_power():
    curve_v = np.array([3.0, 5.0, 15.0, 20.0, 25.0, 30.0])
    curve_p = np.array([0.0, 100.0, 2000.0, 2000.0, 2000.0, 2000.0])
    # 23 m/s lies between 20 * 1.144872 = 22.90 and 25 * 1.144872 = 28.62,
    # both of which carry 2000
    result = _run([23.0], [1.0], curve_v, curve_p)
    assert result == pytest.approx([2000.0])


def test_wind_speed_below_curve_gives_zero():
    # 1 m/s is below both 3 m/s and the corrected minima
    # 3 * 1.069987 = 3.21 and 3 * 0.980387 = 2.94
    result = _run([1.0, 1.0], [1.0, 1.3])
    assert result == pytest.approx([0.0, 0.0])


def test_wind_speed_above_curve_gives_zero():
    # 40 m/s is above both 25 m/s and the corrected maxima
    # 25 * 1.144872 = 28.62 and 25 * 0.961158 = 24.03
    result = _run([40.0, 40.0], [1.0, 1.3])
    assert result == pytest.approx([0.0, 0.0])


def test_output_has_one_value_per_wind_speed():
    result = _run([4.0, 8.0, 12.0, 18.0], [1.1, 1.15, 1.2, 1.25])
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))


# LOOKS WRONG: rho_0 = 1.225 kg/m³ is called the "ambient density", I would expect "standard (reference) air density", because ambient density normally means the density at the site, which here is rho_site.
# NOT SETTLED: the documentation does not name an interpolation method, so should power between corrected curve points be interpolated linearly or in some other way?
# NOT SETTLED: the zero-output limits could be the original or the density-corrected end points of the curve, so which applies to a wind speed lying between the two?
