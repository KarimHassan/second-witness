# generated: astra / code-visible / enthalpy-digits
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetMoistAirEnthalpy


@pytest.mark.parametrize(
    "temperature, humidity_ratio, expected_enthalpy",
    [
        (-10.0, 0.002, -5095.2),
        (0.0, 0.010, 25010.0),
        (20.0, 0.008, 40425.6),
        (25.0, 0.010, 50625.0),
        (40.0, 0.020, 91748.0),
    ],
)
def test_moist_air_enthalpy_reference_values(
    temperature, humidity_ratio, expected_enthalpy
):
    # ASHRAE Handbook - Fundamentals (2017), chapter 1, equation 30.
    actual = GetMoistAirEnthalpy(temperature, humidity_ratio)
    np.testing.assert_allclose(actual, expected_enthalpy, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("humidity_ratio", [0.0, 1e-10, 5e-8, 1e-7])
def test_minimum_humidity_ratio(humidity_ratio):
    actual = GetMoistAirEnthalpy(0.0, humidity_ratio)
    np.testing.assert_allclose(actual, 0.2501, rtol=1e-12, atol=1e-12)


def test_water_vapor_latent_heat_at_zero_celsius():
    h1 = GetMoistAirEnthalpy(0.0, 0.001)
    h2 = GetMoistAirEnthalpy(0.0, 0.003)
    latent_heat = (h2 - h1) / 0.002
    np.testing.assert_allclose(latent_heat, 2501000.0, rtol=1e-12)


@pytest.mark.parametrize("humidity_ratio", [0.001, 0.010, 0.025])
def test_specific_heat_at_constant_humidity_ratio(humidity_ratio):
    h1 = GetMoistAirEnthalpy(30.0, humidity_ratio)
    h2 = GetMoistAirEnthalpy(50.0, humidity_ratio)
    specific_heat = (h2 - h1) / 20.0
    expected = 1006.0 + 1860.0 * humidity_ratio
    np.testing.assert_allclose(specific_heat, expected, rtol=1e-12)


@pytest.mark.parametrize("humidity_ratio", [-1e-12, -1e-7, -0.001, -1.0])
def test_negative_humidity_ratio_raises_value_error(humidity_ratio):
    with pytest.raises(ValueError):
        GetMoistAirEnthalpy(25.0, humidity_ratio)
