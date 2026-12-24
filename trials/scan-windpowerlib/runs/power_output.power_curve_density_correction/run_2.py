import numpy as np
import pandas as pd
import pytest

from windpowerlib.power_output import power_curve_density_correction

RHO_0 = 1.225
CURVE_V = np.array([3.0, 5.0, 7.5, 9.0, 10.0, 11.0, 12.5, 15.0, 25.0])
CURVE_P = np.array(
    [10e3, 100e3, 400e3, 700e3, 950e3, 1300e3, 1700e3, 2000e3, 1900e3]
)


def run(wind_speed, density):
    return power_curve_density_correction(
        np.array(wind_speed, dtype=float),
        CURVE_V,
        CURVE_P,
        np.array(density, dtype=float),
    )


def check_node(v_std, exponent, rho, expected_power):
    # At v_site = v_std * (1.225 / rho)**p the corrected curve has P_std.
    v_site = v_std * (RHO_0 / rho) ** exponent
    result = run([v_site], [rho])
    assert np.asarray(result)[0] == pytest.approx(expected_power, rel=1e-8)


def test_standard_density_returns_original_curve_values():
    # (1.225 / 1.225)**p = 1, so v_site = v_std
    speeds = CURVE_V[1:-1]
    result = run(speeds, np.full(speeds.shape, RHO_0))
    np.testing.assert_allclose(result, CURVE_P[1:-1], rtol=1e-8)


def test_low_density_exponent_one_third():
    # v_site = 5 * 1.225**(1/3) = 5 * 1.069987 = 5.34993 -> 100 kW
    check_node(5.0, 1 / 3, 1.0, 100e3)


def test_low_density_at_7_5():
    # v_site = 7.5 * 1.225**(1/3) = 7.5 * 1.069987 = 8.02490 -> 400 kW
    check_node(7.5, 1 / 3, 1.0, 400e3)


def test_low_density_transition_at_9():
    # p = 9/15 - 1/6 = 0.433333
    # v_site = 9 * 1.225**0.433333 = 9 * 1.091924 = 9.82732 -> 700 kW
    check_node(9.0, 9 / 15 - 1 / 6, 1.0, 700e3)


def test_low_density_transition_at_10():
    # p = 10/15 - 1/6 = 0.5
    # v_site = 10 * 1.225**0.5 = 10 * 1.106797 = 11.06797 -> 950 kW
    check_node(10.0, 0.5, 1.0, 950e3)


def test_low_density_transition_at_11():
    # p = 11/15 - 1/6 = 0.566667
    # v_site = 11 * 1.225**0.566667 = 11 * 1.121873 = 12.34060 -> 1300 kW
    check_node(11.0, 11 / 15 - 1 / 6, 1.0, 1300e3)


def test_low_density_at_12_5():
    # v_site = 12.5 * 1.225**(2/3) = 12.5 * 1.144872 = 14.31090 -> 1700 kW
    check_node(12.5, 2 / 3, 1.0, 1700e3)


def test_low_density_exponent_two_thirds():
    # v_site = 15 * 1.225**(2/3) = 15 * 1.144872 = 17.17308 -> 2000 kW
    check_node(15.0, 2 / 3, 1.0, 2000e3)


def test_high_density_exponent_one_third():
    # v_site = 5 * (1.225/1.3)**(1/3) = 5 * 0.980387 = 4.90193 -> 100 kW
    check_node(5.0, 1 / 3, 1.3, 100e3)


def test_high_density_transition():
    # v_site = 10 * (1.225/1.3)**0.5 = 10 * 0.970725 = 9.70725 -> 950 kW
    check_node(10.0, 0.5, 1.3, 950e3)


def test_high_density_exponent_two_thirds():
    # v_site = 15 * (1.225/1.3)**(2/3) = 15 * 0.961159 = 14.41738 -> 2000 kW
    check_node(15.0, 2 / 3, 1.3, 2000e3)


def test_each_time_step_uses_its_own_density():
    densities = np.array([1.0, 1.225, 1.3])
    # 10 * (1.225/rho)**0.5 = [11.06797, 10.0, 9.70725]; each -> 950 kW
    speeds = 10.0 * (RHO_0 / densities) ** 0.5
    result = run(speeds, densities)
    np.testing.assert_allclose(result, [950e3, 950e3, 950e3], rtol=1e-8)


def test_zero_power_far_outside_curve():
    # Corrected curve limits: rho=1.0 gives 3.21 to 28.62 m/s,
    # rho=1.3 gives 2.94 to 24.03 m/s; 0.5 and 40 are outside all limits.
    result = run([0.5, 40.0, 0.5, 40.0], [1.0, 1.0, 1.3, 1.3])
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0, 0.0])


def test_series_wind_speed_returns_series():
    # v_site = v_std at 1.225 kg/m3, so output is [100 kW, 950 kW]
    result = power_curve_density_correction(
        pd.Series([5.0, 10.0]), CURVE_V, CURVE_P, pd.Series([RHO_0, RHO_0])
    )
    assert isinstance(result, pd.Series)
    np.testing.assert_allclose(result.values, [100e3, 950e3], rtol=1e-8)


def test_numpy_wind_speed_returns_numpy_array():
    result = run([5.0], [RHO_0])
    assert isinstance(result, np.ndarray)


# LOOKS WRONG: rho_0 = 1.225 kg/m³ is called the "ambient density", I would expect "standard (reference) air density", because ambient density suggests the conditions at the site, which are rho_site.

# NOT SETTLED: the interpolation between corrected power curve points is not stated, so should it be linear or something else?
# NOT SETTLED: "zero outside the minimum and maximum wind speed given in the power curve" may mean the standard or the density-corrected curve, so which limits apply to a wind speed lying between the two?
