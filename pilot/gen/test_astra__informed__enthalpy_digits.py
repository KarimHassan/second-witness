# generated: astra / informed / enthalpy-digits
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetMoistAirEnthalpy


# ASHRAE Handbook - Fundamentals (2017), chapter 1, equation 30:
# h = 1.006 * T + W * (2501 + 1.86 * T) in kJ/kg dry air.
# Multiply by 1000 to obtain J/kg dry air.


@pytest.mark.parametrize(
    "temperature, humidity_ratio, expected",
    [
        (0.0, 0.010, 25010.0),  # 1000 * (1.006 * 0 + 0.010 * (2501 + 1.86 * 0))
        (25.0, 0.010, 50625.0),  # 1000 * (1.006 * 25 + 0.010 * (2501 + 1.86 * 25))
        (40.0, 0.020, 91748.0),  # 1000 * (1.006 * 40 + 0.020 * (2501 + 1.86 * 40))
        (-10.0, 0.001, -7577.6),  # 1000 * (1.006 * -10 + 0.001 * (2501 + 1.86 * -10))
        (10.0, 0.005, 22658.0),  # 1000 * (1.006 * 10 + 0.005 * (2501 + 1.86 * 10))
    ],
)
def test_moist_air_enthalpy_ashrae_equation(temperature, humidity_ratio, expected):
    actual = GetMoistAirEnthalpy(temperature, humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize(
    "humidity_ratio, expected",
    [
        (0.0, 20120.25382),  # 1000 * (1.006 * 20 + 1e-7 * (2501 + 1.86 * 20))
        (5e-8, 20120.25382),  # 1000 * (1.006 * 20 + 1e-7 * (2501 + 1.86 * 20))
        (1e-7, 20120.25382),  # 1000 * (1.006 * 20 + 1e-7 * (2501 + 1.86 * 20))
        (2e-7, 20120.50764),  # 1000 * (1.006 * 20 + 2e-7 * (2501 + 1.86 * 20))
    ],
)
def test_moist_air_enthalpy_minimum_humidity_ratio(humidity_ratio, expected):
    # PsychroLib bounds nonnegative humidity ratios below 1e-7 to 1e-7.
    actual = GetMoistAirEnthalpy(20.0, humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("humidity_ratio", [-1e-12, -0.001, -1.0])
def test_moist_air_enthalpy_rejects_negative_humidity_ratio(humidity_ratio):
    with pytest.raises(ValueError):
        GetMoistAirEnthalpy(25.0, humidity_ratio)
