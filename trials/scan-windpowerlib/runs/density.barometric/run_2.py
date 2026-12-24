import numpy as np
import pytest

from windpowerlib.density import barometric

# The documentation gives no numbers for rho_0, T_0 and p_0. These tests take
# them to be the standard atmosphere at sea level:
#   rho_0 = 1.225 kg/m^3, T_0 = 288.15 K, p_0 = 101325 Pa
# Factor per hPa: rho_0 * T_0 * 100 / p_0
#   = 1.225 * 288.15 * 100 / 101325 = 0.348367876
# REL allows for rounded constants (for example p_0 = 101330 Pa).
REL = 1e-4


def test_standard_conditions_return_standard_density():
    # (101325/100 - 0/8) * 0.348367876 / 288.15 = 1.225
    result = barometric(np.array([101325.0]), 0, 0, np.array([288.15]))
    np.testing.assert_allclose(result, [1.225], rtol=REL)


def test_hub_above_pressure_height():
    # (1013.25 - 100/8) = 1000.75 hPa
    # 1000.75 * 0.348367876 / 288.15 = 1.20988773
    result = barometric(np.array([101325.0]), 0, 100, np.array([288.15]))
    np.testing.assert_allclose(result, [1.20988773], rtol=REL)


def test_nonzero_pressure_height():
    # (1000 - (90 - 10)/8) = 990 hPa
    # 990 * 0.348367876 / 280 = 1.23172928
    result = barometric(np.array([100000.0]), 10, 90, np.array([280.0]))
    np.testing.assert_allclose(result, [1.23172928], rtol=REL)


def test_hub_below_pressure_height():
    # (900 - (120 - 200)/8) = 910 hPa
    # 910 * 0.348367876 / 270 = 1.17412877
    result = barometric(np.array([90000.0]), 200, 120, np.array([270.0]))
    np.testing.assert_allclose(result, [1.17412877], rtol=REL)


def test_arrays_are_evaluated_elementwise():
    # (1013.25 - 80/8) = 1003.25 hPa
    # 1003.25 * 0.348367876 / 288.15 = 1.21291019
    # (1000 - 80/8) = 990 hPa
    # 990 * 0.348367876 / 273.15 = 1.26261833
    result = barometric(
        np.array([101325.0, 100000.0]), 0, 80, np.array([288.15, 273.15])
    )
    np.testing.assert_allclose(result, [1.21291019, 1.26261833], rtol=REL)


def test_density_is_inversely_proportional_to_temperature():
    # Same pressure and heights, so rho(250 K) / rho(300 K) = 300 / 250 = 1.2
    result = barometric(
        np.array([100000.0, 100000.0]), 0, 100, np.array([250.0, 300.0])
    )
    assert result[0] / result[1] == pytest.approx(1.2, rel=1e-12)


def test_only_height_difference_matters():
    # hub_height - pressure_height = 90 m in both calls
    pressure = np.array([100000.0])
    temperature = np.array([280.0])
    low = barometric(pressure, 10, 100, temperature)
    high = barometric(pressure, 510, 600, temperature)
    np.testing.assert_allclose(low, high, rtol=1e-12)


# LOOKS WRONG: the function is said to use "the barometric height equation", I would expect that name to mean the exponential pressure-height law, and the stated equation is instead a linear approximation with a fixed -1/8 hPa/m gradient that loses accuracy over large height differences or away from near-surface conditions.
# LOOKS WRONG: p_0, rho_0 and T_0 are called "ambient" values, I would expect "standard reference" values, since they are fixed normalising constants and not the conditions measured at the site.

# NOT SETTLED: the numerical values of rho_0, T_0 and p_0 are not given; are they 1.225 kg/m³, 288.15 K and 101325 Pa, or a rounded or different reference set?
# NOT SETTLED: the height datum is not stated; are pressure_height and hub_height both measured above ground, and how should pressure data referenced to sea level be supplied?
