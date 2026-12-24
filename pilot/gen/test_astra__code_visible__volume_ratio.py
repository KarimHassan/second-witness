# generated: astra / code-visible / volume-ratio
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetMoistAirVolume


@pytest.mark.parametrize(
    "temperature, humidity_ratio, pressure",
    [
        (-40.0, 0.00005, 101325.0),
        (-10.0, 0.001, 90000.0),
        (0.0, 0.003, 101325.0),
        (15.0, 0.008, 95000.0),
        (25.0, 0.010, 101325.0),
        (30.0, 0.020, 101325.0),
        (40.0, 0.035, 85000.0),
        (60.0, 0.100, 101325.0),
        (80.0, 0.200, 120000.0),
    ],
)
def test_specific_volume_from_dry_air_partial_pressure(
    temperature, humidity_ratio, pressure
):
    # Derive dry-air partial pressure from the humidity ratio, then
    # apply the ideal gas law to one kilogram of dry air.
    molecular_mass_ratio = 0.621945
    dry_air_gas_constant = 287.042
    vapor_pressure = pressure * humidity_ratio / (
        molecular_mass_ratio + humidity_ratio
    )
    dry_air_pressure = pressure - vapor_pressure
    expected = dry_air_gas_constant * (temperature + 273.15) / dry_air_pressure

    actual = GetMoistAirVolume(temperature, humidity_ratio, pressure)

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(
    "humidity_ratio",
    [0.0, 1e-12, 1e-9, 5e-8, 1e-7],
)
def test_minimum_humidity_ratio(humidity_ratio):
    temperature = 25.0
    pressure = 101325.0
    expected = 287.042 * 298.15 * (1.0 + 1.607858 * 1e-7) / pressure

    actual = GetMoistAirVolume(temperature, humidity_ratio, pressure)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "temperature, pressure",
    [
        (0.0, 101325.0),
        (25.0, 80000.0),
        (50.0, 110000.0),
    ],
)
def test_volume_increase_per_unit_humidity_ratio(temperature, pressure):
    low_ratio = 0.001
    high_ratio = 0.003
    low_volume = GetMoistAirVolume(temperature, low_ratio, pressure)
    high_volume = GetMoistAirVolume(temperature, high_ratio, pressure)

    # The slope follows from the specific gas constant of water vapor.
    water_vapor_gas_constant = 461.52
    expected_slope = water_vapor_gas_constant * (temperature + 273.15) / pressure
    actual_slope = (high_volume - low_volume) / (high_ratio - low_ratio)

    np.testing.assert_allclose(actual_slope, expected_slope, rtol=1e-4, atol=0.0)


@pytest.mark.parametrize("humidity_ratio", [0.0, 0.001, 0.010, 0.020])
def test_volume_inversely_proportional_to_pressure(humidity_ratio):
    temperature = 35.0
    pressure_1 = 80000.0
    pressure_2 = 105000.0

    volume_1 = GetMoistAirVolume(temperature, humidity_ratio, pressure_1)
    volume_2 = GetMoistAirVolume(temperature, humidity_ratio, pressure_2)

    np.testing.assert_allclose(
        volume_1 / volume_2, pressure_2 / pressure_1, rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("humidity_ratio", [0.0, 0.0001, 0.001, 0.003])
def test_volume_proportional_to_absolute_temperature(humidity_ratio):
    pressure = 101325.0
    temperature_1 = 0.0
    temperature_2 = 40.0

    volume_1 = GetMoistAirVolume(temperature_1, humidity_ratio, pressure)
    volume_2 = GetMoistAirVolume(temperature_2, humidity_ratio, pressure)

    np.testing.assert_allclose(
        volume_2 / volume_1, 313.15 / 273.15, rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("humidity_ratio", [-1e-12, -1e-7, -0.001, -1.0])
def test_negative_humidity_ratio_raises_value_error(humidity_ratio):
    with pytest.raises(ValueError):
        GetMoistAirVolume(25.0, humidity_ratio, 101325.0)
