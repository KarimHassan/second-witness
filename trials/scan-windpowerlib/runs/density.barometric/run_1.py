import numpy as np
import pytest

from windpowerlib.density import barometric

# The documentation does not give rho_0, T_0 and p_0. These tests use the
# standard atmosphere: rho_0 = 1.225 kg/m3, T_0 = 288.15 K, p_0 = 101325 Pa.
# K = rho_0 * T_0 * 100 / p_0 = 1.225 * 288.15 * 100 / 101325 = 0.34836788
# rho_hub = (p/100 - (h_hub - h_p) / 8) * K / T_hub
# REL also accommodates the rounded value p_0 = 101330 Pa.
REL = 1e-4


def test_standard_conditions_return_standard_density():
    result = barometric(np.array([101325.0]), 0.0, 0.0, np.array([288.15]))
    # (1013.25 - 0) * 0.34836788 / 288.15 = 1.225
    np.testing.assert_allclose(result, [1.225], rtol=REL)


def test_hub_above_pressure_height():
    result = barometric(np.array([100000.0]), 0.0, 100.0, np.array([280.0]))
    # (1000 - 100/8) = 987.5; 987.5 * 0.34836788 / 280 = 1.228619
    np.testing.assert_allclose(result, [1.228619], rtol=REL)


def test_hub_below_pressure_height():
    result = barometric(np.array([90000.0]), 200.0, 120.0, np.array([270.0]))
    # (900 - (-80)/8) = 910; 910 * 0.34836788 / 270 = 1.174129
    np.testing.assert_allclose(result, [1.174129], rtol=REL)


def test_array_inputs_are_evaluated_elementwise():
    pressure = np.array([101325.0, 98000.0])
    temperature = np.array([267.0, 290.0])
    result = barometric(pressure, 10.0, 90.0, temperature)
    # (1013.25 - 80/8) = 1003.25; 1003.25 * 0.34836788 / 267 = 1.308989
    # (980 - 80/8) = 970; 970 * 0.34836788 / 290 = 1.165231
    assert result.shape == (2,)
    np.testing.assert_allclose(result, [1.308989, 1.165231], rtol=REL)


def test_eight_metres_of_height_equals_one_hectopascal():
    temperature = np.array([285.0])
    raised = barometric(np.array([100000.0]), 0.0, 8.0, temperature)
    reduced = barometric(np.array([99900.0]), 0.0, 0.0, temperature)
    # 1000 hPa - 8 m * 1/8 hPa/m = 999 hPa = 99900 Pa
    np.testing.assert_allclose(raised, reduced, rtol=1e-12)


def test_only_height_difference_matters():
    pressure = np.array([99000.0])
    temperature = np.array([283.0])
    low = barometric(pressure, 0.0, 100.0, temperature)
    high = barometric(pressure, 500.0, 600.0, temperature)
    # h_hub - h_p = 100 m in both cases
    np.testing.assert_allclose(low, high, rtol=1e-12)


def test_density_is_inversely_proportional_to_temperature():
    pressure = np.array([100000.0, 100000.0])
    temperature = np.array([250.0, 300.0])
    result = barometric(pressure, 0.0, 80.0, temperature)
    # rho(250 K) / rho(300 K) = 300 / 250 = 1.2
    assert result[0] / result[1] == pytest.approx(1.2, rel=1e-12)


def test_inputs_are_not_modified():
    pressure = np.array([100000.0])
    temperature = np.array([280.0])
    barometric(pressure, 0.0, 100.0, temperature)
    np.testing.assert_array_equal(pressure, [100000.0])
    np.testing.assert_array_equal(temperature, [280.0])


# LOOKS WRONG: the method is called the "barometric height equation", but I would expect that name to mean the exponential pressure-height law; the stated equation is a linear approximation with a fixed -1/8 hPa/m gradient, which loses accuracy over large height differences or far from near-surface conditions.

# NOT SETTLED: no values are given for rho_0, T_0 and p_0 (the tests assume 1.225 kg/m³, 288.15 K and 101325 Pa); which values, including 101325 or 101330 Pa, does the author intend?
