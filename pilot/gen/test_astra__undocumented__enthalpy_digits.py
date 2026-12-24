# generated: astra / undocumented / enthalpy-digits
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetMoistAirEnthalpy


@pytest.mark.parametrize(
    "temperature, humidity_ratio, expected_enthalpy",
    [
        (0.0, 0.010, 25010.0),
        (25.0, 0.010, 50625.0),
        (40.0, 0.020, 91748.0),
        (-10.0, 0.001, -7577.6),
        (20.0, 0.005, 32811.0),
        (30.0, 0.015, 68532.0),
    ],
)
def test_moist_air_enthalpy_reference_values(
    temperature, humidity_ratio, expected_enthalpy
):
    # ASHRAE SI equation, expressed in J/kg of dry air.
    actual = GetMoistAirEnthalpy(temperature, humidity_ratio)
    np.testing.assert_allclose(actual, expected_enthalpy, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("temperature", [-40.0, -5.0, 0.0, 15.0, 35.0, 60.0])
@pytest.mark.parametrize("humidity_ratio", [1e-7, 1e-5, 0.001, 0.01, 0.025])
def test_moist_air_enthalpy_ashrae_equation(temperature, humidity_ratio):
    dry_air_enthalpy = 1006.0 * temperature
    water_vapor_enthalpy = 2501000.0 + 1860.0 * temperature
    expected = dry_air_enthalpy + humidity_ratio * water_vapor_enthalpy

    actual = GetMoistAirEnthalpy(temperature, humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("humidity_ratio", [0.0, 1e-12, 5e-8, 1e-7])
@pytest.mark.parametrize("temperature", [-20.0, 0.0, 25.0])
def test_minimum_humidity_ratio(temperature, humidity_ratio):
    expected = 1006.0 * temperature + 1e-7 * (2501000.0 + 1860.0 * temperature)
    actual = GetMoistAirEnthalpy(temperature, humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("humidity_ratio", [-1e-12, -1e-7, -0.001, -1.0])
def test_negative_humidity_ratio_raises_value_error(humidity_ratio):
    with pytest.raises(ValueError):
        GetMoistAirEnthalpy(25.0, humidity_ratio)


@pytest.mark.parametrize("temperature", [-10.0, 0.0, 25.0, 50.0])
def test_enthalpy_change_with_humidity_ratio(temperature):
    lower_ratio = 0.001
    upper_ratio = 0.010
    actual_change = GetMoistAirEnthalpy(
        temperature, upper_ratio
    ) - GetMoistAirEnthalpy(temperature, lower_ratio)
    expected_change = (upper_ratio - lower_ratio) * (
        2501000.0 + 1860.0 * temperature
    )
    np.testing.assert_allclose(
        actual_change, expected_change, rtol=1e-12, atol=1e-9
    )


@pytest.mark.parametrize("humidity_ratio", [1e-7, 0.001, 0.010, 0.025])
def test_enthalpy_change_with_temperature(humidity_ratio):
    lower_temperature = 10.0
    upper_temperature = 35.0
    actual_change = GetMoistAirEnthalpy(
        upper_temperature, humidity_ratio
    ) - GetMoistAirEnthalpy(lower_temperature, humidity_ratio)
    expected_change = (upper_temperature - lower_temperature) * (
        1006.0 + 1860.0 * humidity_ratio
    )
    np.testing.assert_allclose(
        actual_change, expected_change, rtol=1e-12, atol=1e-9
    )
