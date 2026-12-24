# generated: astra / doc-only / psychrolib.GetStandardAtmPressure
import numpy as np
import pytest
import psychrolib
from psychrolib import GetStandardAtmPressure

psychrolib.SetUnitSystem(psychrolib.SI)


@pytest.mark.parametrize(
    "altitude, expected_pressure",
    [
        (-500.0, 101325.0 * 1.01127885**5.2559),  # 101325 * (1 - 2.25577e-5 * -500)**5.2559
        (-100.0, 101325.0 * 1.00225577**5.2559),  # 101325 * (1 - 2.25577e-5 * -100)**5.2559
        (0.0, 101325.0),  # 101325 * (1 - 2.25577e-5 * 0)**5.2559
        (1.0, 101325.0 * 0.9999774423**5.2559),  # 101325 * (1 - 2.25577e-5 * 1)**5.2559
        (100.0, 101325.0 * 0.99774423**5.2559),  # 101325 * (1 - 2.25577e-5 * 100)**5.2559
        (500.0, 101325.0 * 0.98872115**5.2559),  # 101325 * (1 - 2.25577e-5 * 500)**5.2559
        (1000.0, 101325.0 * 0.9774423**5.2559),  # 101325 * (1 - 2.25577e-5 * 1000)**5.2559
        (1500.0, 101325.0 * 0.96616345**5.2559),  # 101325 * (1 - 2.25577e-5 * 1500)**5.2559
        (2000.0, 101325.0 * 0.9548846**5.2559),  # 101325 * (1 - 2.25577e-5 * 2000)**5.2559
        (3000.0, 101325.0 * 0.9323269**5.2559),  # 101325 * (1 - 2.25577e-5 * 3000)**5.2559
        (5000.0, 101325.0 * 0.8872115**5.2559),  # 101325 * (1 - 2.25577e-5 * 5000)**5.2559
        (8000.0, 101325.0 * 0.8195384**5.2559),  # 101325 * (1 - 2.25577e-5 * 8000)**5.2559
        (10000.0, 101325.0 * 0.774423**5.2559),  # 101325 * (1 - 2.25577e-5 * 10000)**5.2559
        (11000.0, 101325.0 * 0.7518653**5.2559),  # 101325 * (1 - 2.25577e-5 * 11000)**5.2559
    ],
)
def test_standard_atm_pressure_ashrae_equation_3(altitude, expected_pressure):
    actual_pressure = GetStandardAtmPressure(altitude)
    np.testing.assert_allclose(actual_pressure, expected_pressure, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("altitude", [-123.45, 0.25, 1234.56, 4567.89, 8848.86])
def test_standard_atm_pressure_fractional_altitudes(altitude):
    # ASHRAE (2017), chapter 1, equation 3: P = 101325 * (1 - 2.25577e-5 * Z)**5.2559 Pa
    expected_pressure = 101325.0 * (1.0 - 2.25577e-5 * altitude) ** 5.2559
    actual_pressure = GetStandardAtmPressure(altitude)
    np.testing.assert_allclose(actual_pressure, expected_pressure, rtol=1e-12, atol=0.0)
