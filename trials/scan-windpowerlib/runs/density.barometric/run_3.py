import numpy as np
import pytest

from windpowerlib.density import barometric

# Documented equation:
#   rho_hub = (p/100 - (h_hub - h_p)/8) * rho_0 * T_0 * 100 / (p_0 * T_hub)
# Reference values are those of the standard atmosphere:
#   rho_0 = 1.225 kg/m^3, T_0 = 288.15 K, p_0 = 101325 Pa = 1013.25 hPa
# REL allows for a rounded p_0 (e.g. 101330 Pa, a relative difference of 4.9e-5).
REL = 1e-4


def test_standard_conditions_with_iso_reference_values():
    result = barometric(np.array([101325.0]), 0.0, 0.0, np.array([288.15]))
    # (1013.25 - 0) * 1.225 * 288.15 * 100 / (101325 * 288.15) = 1.225
    np.testing.assert_allclose(result, [1.225], rtol=1e-6)


def test_hub_above_pressure_height():
    result = barometric(np.array([101325.0]), 0.0, 100.0, np.array([288.15]))
    # p_hub = 1013.25 - 100/8 = 1000.75 hPa
    # rho = 1.225 * 1000.75 / 1013.25 = 1.209888
    np.testing.assert_allclose(result, [1.209888], rtol=REL)


def test_hub_below_pressure_height():
    result = barometric(np.array([101325.0]), 100.0, 20.0, np.array([288.15]))
    # p_hub = 1013.25 - (20 - 100)/8 = 1023.25 hPa
    # rho = 1.225 * 1023.25 / 1013.25 = 1.237090
    np.testing.assert_allclose(result, [1.237090], rtol=REL)


def test_non_standard_pressure_and_temperature():
    result = barometric(np.array([100000.0]), 10.0, 90.0, np.array([268.15]))
    # p_hub = 100000/100 - (90 - 10)/8 = 990 hPa
    # rho = 990 * 1.225 * 288.15 * 100 / (101325 * 268.15) = 1.286145
    expected = 990 * 1.225 * 288.15 * 100 / (101325 * 268.15)
    np.testing.assert_allclose(result, [expected], rtol=REL)


def test_array_input_is_evaluated_elementwise():
    pressure = np.array([101325.0, 98000.0, 103000.0])
    temperature = np.array([288.15, 275.0, 300.0])
    result = barometric(pressure, 0.0, 80.0, temperature)
    # p_hub = p/100 - 80/8 = [1003.25, 970.0, 1020.0] hPa
    # rho = p_hub * 1.225 * 288.15 * 100 / (101325 * T)
    expected = np.array(
        [
            1003.25 * 1.225 * 288.15 * 100 / (101325 * 288.15),
            970.0 * 1.225 * 288.15 * 100 / (101325 * 275.0),
            1020.0 * 1.225 * 288.15 * 100 / (101325 * 300.0),
        ]
    )
    assert result.shape == (3,)
    np.testing.assert_allclose(result, expected, rtol=REL)


def test_only_height_difference_matters():
    pressure = np.array([99000.0])
    temperature = np.array([280.0])
    low = barometric(pressure, 10.0, 110.0, temperature)
    high = barometric(pressure, 510.0, 610.0, temperature)
    # h_hub - h_p = 100 m in both cases
    np.testing.assert_allclose(low, high, rtol=1e-12)


def test_density_is_inversely_proportional_to_temperature():
    pressure = np.array([100000.0, 100000.0])
    result = barometric(pressure, 0.0, 100.0, np.array([250.0, 300.0]))
    # rho(250 K) / rho(300 K) = 300 / 250 = 1.2
    assert result[0] / result[1] == pytest.approx(1.2, rel=1e-12)


def test_pressure_gradient_is_one_hpa_per_eight_metres():
    pressure = np.array([100000.0])
    temperature = np.array([288.15])
    at_data_height = barometric(pressure, 0.0, 0.0, temperature)
    above = barometric(pressure, 0.0, 8.0, temperature)
    # 8 m * 1/8 hPa/m = 1 hPa
    # delta rho = -1 * 1.225 * 288.15 * 100 / (101325 * 288.15) = -0.001208981
    np.testing.assert_allclose(above - at_data_height, [-0.001208981], rtol=REL)


# LOOKS WRONG: the function is called the "barometric height equation", but I would expect that name to mean the exponential pressure-height law, whereas the stated equation is a linear -1/8 hPa/m approximation that loses accuracy as the height difference or departure from near-ground conditions grows.
# LOOKS WRONG: p_0, rho_0 and T_0 are called "ambient" values, but I would expect fixed standard (reference) values, since actual ambient conditions at the site are what the inputs and result describe.

# NOT SETTLED: the numerical values of p_0, rho_0 and T_0 are not given (the tests assume 101325 Pa, 1.225 kg/m^3 and 288.15 K); which values, including any rounding of p_0, are intended?
