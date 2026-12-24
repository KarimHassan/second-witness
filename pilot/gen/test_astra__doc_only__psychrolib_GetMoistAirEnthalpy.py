# generated: astra / doc-only / psychrolib.GetMoistAirEnthalpy
import numpy as np
import pytest
import psychrolib
from psychrolib import GetMoistAirEnthalpy

psychrolib.SetUnitSystem(psychrolib.SI)


# ASHRAE Handbook - Fundamentals (2017), Chapter 1, Equation 30:
# h = 1.006 * T + W * (2501 + 1.86 * T)  [kJ/kg dry air]
# Multiply by 1000 to convert kJ/kg to J/kg.


@pytest.mark.parametrize(
    "temperature, humidity_ratio, expected",
    [
        (0.0, 0.003, 7503.0),  # 1000 * (1.006 * 0 + 0.003 * (2501 + 1.86 * 0))
        (25.0, 0.010, 50625.0),  # 1000 * (1.006 * 25 + 0.010 * (2501 + 1.86 * 25))
        (40.0, 0.025, 104625.0),  # 1000 * (1.006 * 40 + 0.025 * (2501 + 1.86 * 40))
        (-20.0, 0.0005, -18888.1),  # 1000 * (1.006 * -20 + 0.0005 * (2501 + 1.86 * -20))
        (-5.0, 0.002, -46.6),  # 1000 * (1.006 * -5 + 0.002 * (2501 + 1.86 * -5))
        (10.0, 0.005, 22658.0),  # 1000 * (1.006 * 10 + 0.005 * (2501 + 1.86 * 10))
        (100.0, 0.100, 369300.0),  # 1000 * (1.006 * 100 + 0.100 * (2501 + 1.86 * 100))
        (0.0, 1e-7, 0.2501),  # 1000 * (1.006 * 0 + 1e-7 * (2501 + 1.86 * 0))
    ],
)
def test_moist_air_enthalpy_si(temperature, humidity_ratio, expected):
    actual = GetMoistAirEnthalpy(temperature, humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (0.0, 0.0),  # 1000 * (1.006 * 0 + 0 * (2501 + 1.86 * 0))
        (25.0, 25150.0),  # 1000 * (1.006 * 25 + 0 * (2501 + 1.86 * 25))
        (-20.0, -20120.0),  # 1000 * (1.006 * -20 + 0 * (2501 + 1.86 * -20))
    ],
)
def test_dry_air_enthalpy_si(temperature, expected):
    actual = GetMoistAirEnthalpy(temperature, 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)
