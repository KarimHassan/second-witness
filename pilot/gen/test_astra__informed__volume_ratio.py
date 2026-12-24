# generated: astra / informed / volume-ratio
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetMoistAirVolume


# ASHRAE Fundamentals (2017), ch. 1, eq. 26:
# v = R_da * T_K * (1 + 1.607858 * W) / P
# R_da = 287.042 J/(kg_da K), T_K = T_C + 273.15, P in Pa.
# PsychroLib bounds nonnegative humidity ratios below 1e-7 kg/kg.


@pytest.mark.parametrize(
    "temperature, humidity_ratio, pressure, expected",
    [
        (
            25.0,
            0.010,
            101325.0,
            # 287.042 * (25 + 273.15) * (1 + 1.607858 * 0.010) / 101325
            287.042 * 298.15 * 1.01607858 / 101325.0,
        ),
        (
            0.0,
            0.003,
            101325.0,
            # 287.042 * (0 + 273.15) * (1 + 1.607858 * 0.003) / 101325
            287.042 * 273.15 * 1.004823574 / 101325.0,
        ),
        (
            -20.0,
            0.0005,
            90000.0,
            # 287.042 * (-20 + 273.15) * (1 + 1.607858 * 0.0005) / 90000
            287.042 * 253.15 * 1.000803929 / 90000.0,
        ),
        (
            40.0,
            0.030,
            100000.0,
            # 287.042 * (40 + 273.15) * (1 + 1.607858 * 0.030) / 100000
            287.042 * 313.15 * 1.04823574 / 100000.0,
        ),
        (
            30.0,
            0.020,
            75000.0,
            # 287.042 * (30 + 273.15) * (1 + 1.607858 * 0.020) / 75000
            287.042 * 303.15 * 1.03215716 / 75000.0,
        ),
        (
            60.0,
            0.100,
            101325.0,
            # 287.042 * (60 + 273.15) * (1 + 1.607858 * 0.100) / 101325
            287.042 * 333.15 * 1.1607858 / 101325.0,
        ),
    ],
)
def test_moist_air_volume_ashrae_equation(
    temperature, humidity_ratio, pressure, expected
):
    actual = GetMoistAirVolume(temperature, humidity_ratio, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("humidity_ratio", [0.0, 1e-10, 5e-8, 1e-7])
def test_moist_air_volume_minimum_humidity_ratio(humidity_ratio):
    # 287.042 * (20 + 273.15) * (1 + 1.607858 * 1e-7) / 101325
    expected = 287.042 * 293.15 * 1.0000001607858 / 101325.0
    actual = GetMoistAirVolume(20.0, humidity_ratio, 101325.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_moist_air_volume_above_minimum_humidity_ratio():
    # 287.042 * (20 + 273.15) * (1 + 1.607858 * 2e-7) / 101325
    expected = 287.042 * 293.15 * 1.0000003215716 / 101325.0
    actual = GetMoistAirVolume(20.0, 2e-7, 101325.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("humidity_ratio", [-1e-12, -1e-7, -0.01, -1.0])
def test_moist_air_volume_rejects_negative_humidity_ratio(humidity_ratio):
    with pytest.raises(ValueError):
        GetMoistAirVolume(25.0, humidity_ratio, 101325.0)
