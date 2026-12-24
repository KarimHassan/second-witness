# generated: astra / doc-only / psychrolib.GetMoistAirVolume
import numpy as np
import pytest
import psychrolib
from psychrolib import GetMoistAirVolume

psychrolib.SetUnitSystem(psychrolib.SI)


# ASHRAE Fundamentals (2017), ch. 1, eq. 26:
# v = R_da * T_absolute * (1 + 1.607858 * W) / P
# R_da = 287.042 J/(kg*K), T_absolute = TDryBulb + 273.15 K.
# Specific volume is expressed in m^3 per kg of dry air.


@pytest.mark.parametrize(
    "temperature, humidity_ratio, pressure, expected",
    [
        (
            25.0, 0.010, 101325.0,
            287.042 * 298.15 * 1.01607858 / 101325.0,
            # 287.042 * (25 + 273.15) * (1 + 1.607858 * 0.010) / 101325
        ),
        (
            0.0, 0.003, 101325.0,
            287.042 * 273.15 * 1.004823574 / 101325.0,
            # 287.042 * (0 + 273.15) * (1 + 1.607858 * 0.003) / 101325
        ),
        (
            -20.0, 0.0005, 95000.0,
            287.042 * 253.15 * 1.000803929 / 95000.0,
            # 287.042 * (-20 + 273.15) * (1 + 1.607858 * 0.0005) / 95000
        ),
        (
            -40.0, 0.00005, 80000.0,
            287.042 * 233.15 * 1.0000803929 / 80000.0,
            # 287.042 * (-40 + 273.15) * (1 + 1.607858 * 0.00005) / 80000
        ),
        (
            15.0, 0.007, 70000.0,
            287.042 * 288.15 * 1.011255006 / 70000.0,
            # 287.042 * (15 + 273.15) * (1 + 1.607858 * 0.007) / 70000
        ),
        (
            35.0, 0.025, 101325.0,
            287.042 * 308.15 * 1.04019645 / 101325.0,
            # 287.042 * (35 + 273.15) * (1 + 1.607858 * 0.025) / 101325
        ),
        (
            50.0, 0.050, 90000.0,
            287.042 * 323.15 * 1.0803929 / 90000.0,
            # 287.042 * (50 + 273.15) * (1 + 1.607858 * 0.050) / 90000
        ),
        (
            80.0, 0.100, 110000.0,
            287.042 * 353.15 * 1.1607858 / 110000.0,
            # 287.042 * (80 + 273.15) * (1 + 1.607858 * 0.100) / 110000
        ),
        (
            100.0, 0.200, 101325.0,
            287.042 * 373.15 * 1.3215716 / 101325.0,
            # 287.042 * (100 + 273.15) * (1 + 1.607858 * 0.200) / 101325
        ),
        (
            22.75, 0.0125, 98654.3,
            287.042 * 295.90 * 1.020098225 / 98654.3,
            # 287.042 * (22.75 + 273.15) * (1 + 1.607858 * 0.0125) / 98654.3
        ),
        (
            20.0, 0.000001, 101325.0,
            287.042 * 293.15 * 1.000001607858 / 101325.0,
            # 287.042 * (20 + 273.15) * (1 + 1.607858 * 0.000001) / 101325
        ),
    ],
)
def test_moist_air_volume_equation(temperature, humidity_ratio, pressure, expected):
    actual = GetMoistAirVolume(temperature, humidity_ratio, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "temperature, pressure, expected",
    [
        (
            -10.0, 80000.0,
            287.042 * 263.15 / 80000.0,
            # 287.042 * (-10 + 273.15) * (1 + 1.607858 * 0) / 80000
        ),
        (
            0.0, 101325.0,
            287.042 * 273.15 / 101325.0,
            # 287.042 * (0 + 273.15) * (1 + 1.607858 * 0) / 101325
        ),
        (
            25.0, 101325.0,
            287.042 * 298.15 / 101325.0,
            # 287.042 * (25 + 273.15) * (1 + 1.607858 * 0) / 101325
        ),
        (
            60.0, 105000.0,
            287.042 * 333.15 / 105000.0,
            # 287.042 * (60 + 273.15) * (1 + 1.607858 * 0) / 105000
        ),
    ],
)
def test_moist_air_volume_dry_air_limit(temperature, pressure, expected):
    actual = GetMoistAirVolume(temperature, 0.0, pressure)
    # Allow a relative deviation of 0.2 parts per million at the dry-air limit.
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=0.0)


def test_moist_air_volume_inverse_pressure_dependence():
    volume_low_pressure = GetMoistAirVolume(25.0, 0.010, 60000.0)
    volume_high_pressure = GetMoistAirVolume(25.0, 0.010, 100000.0)
    expected_ratio = 100000.0 / 60000.0  # v1/v2 = P2/P1 = 100000/60000
    np.testing.assert_allclose(
        volume_low_pressure / volume_high_pressure,
        expected_ratio,
        rtol=1e-12,
        atol=0.0,
    )


def test_moist_air_volume_absolute_temperature_dependence():
    volume_cold = GetMoistAirVolume(-10.0, 0.001, 101325.0)
    volume_warm = GetMoistAirVolume(40.0, 0.001, 101325.0)
    expected_ratio = 313.15 / 263.15  # (40 + 273.15) / (-10 + 273.15)
    np.testing.assert_allclose(
        volume_warm / volume_cold,
        expected_ratio,
        rtol=1e-12,
        atol=0.0,
    )


def test_moist_air_volume_humidity_dependence():
    volume_low_humidity = GetMoistAirVolume(35.0, 0.005, 101325.0)
    volume_high_humidity = GetMoistAirVolume(35.0, 0.025, 101325.0)
    expected_difference = 287.042 * 308.15 * 1.607858 * 0.020 / 101325.0
    # 287.042 * (35 + 273.15) * 1.607858 * (0.025 - 0.005) / 101325
    np.testing.assert_allclose(
        volume_high_humidity - volume_low_humidity,
        expected_difference,
        rtol=1e-12,
        atol=0.0,
    )
