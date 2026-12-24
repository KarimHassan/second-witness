# generated: astra / informed / atm-exponent
import numpy as np
import pytest
import psychrolib
from psychrolib import GetStandardAtmPressure

psychrolib.SetUnitSystem(psychrolib.SI)


# ASHRAE Handbook - Fundamentals (2017), ch. 1, eq. 3 (SI):
# P = 101325 * (1 - 2.25577e-5 * Z)**5.2559, with Z in m and P in Pa.
@pytest.mark.parametrize(
    "altitude_m, expected_pa",
    [
        (-500.0, 101325.0 * (1.0 + 0.01127885) ** 5.2559),  # 2.25577e-5 * (-500) = -0.01127885
        (0.0, 101325.0),  # 101325 * (1 - 2.25577e-5 * 0)**5.2559 = 101325
        (100.0, 101325.0 * 0.99774423 ** 5.2559),  # 1 - 2.25577e-5 * 100 = 0.99774423
        (500.0, 101325.0 * 0.98872115 ** 5.2559),  # 1 - 2.25577e-5 * 500 = 0.98872115
        (1000.0, 101325.0 * 0.9774423 ** 5.2559),  # 1 - 2.25577e-5 * 1000 = 0.9774423
        (2000.0, 101325.0 * 0.9548846 ** 5.2559),  # 1 - 2.25577e-5 * 2000 = 0.9548846
        (3000.0, 101325.0 * 0.9323269 ** 5.2559),  # 1 - 2.25577e-5 * 3000 = 0.9323269
        (5000.0, 101325.0 * 0.8872115 ** 5.2559),  # 1 - 2.25577e-5 * 5000 = 0.8872115
        (8000.0, 101325.0 * 0.8195384 ** 5.2559),  # 1 - 2.25577e-5 * 8000 = 0.8195384
        (11000.0, 101325.0 * 0.7518653 ** 5.2559),  # 1 - 2.25577e-5 * 11000 = 0.7518653
    ],
)
def test_standard_atm_pressure_si(altitude_m, expected_pa):
    actual_pa = GetStandardAtmPressure(altitude_m)
    np.testing.assert_allclose(actual_pa, expected_pa, rtol=1e-12, atol=0.0)
