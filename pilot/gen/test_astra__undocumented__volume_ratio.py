# generated: astra / undocumented / volume-ratio
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetMoistAirVolume


@pytest.mark.parametrize(
    "temperature, humidity_ratio, pressure",
    [
        (-20.0, 0.0005, 101325.0),
        (0.0, 0.003, 101325.0),
        (15.0, 0.008, 90000.0),
        (25.0, 0.010, 101325.0),
        (30.0, 0.020, 101325.0),
        (40.0, 0.040, 85000.0),
        (60.0, 0.100, 110000.0),
        (80.0, 0.250, 101325.0),
    ],
)
def test_moist_air_volume_ideal_gas_law(temperature, humidity_ratio, pressure):
    # Ideal gas mixture per kilogram of dry air, using independent
    # specific gas constants in J/(kg K).
    r_dry_air = 287.042
    r_water_vapor = 461.525
    temperature_kelvin = temperature + 273.15
    expected = (
        (r_dry_air + humidity_ratio * r_water_vapor)
        * temperature_kelvin
        / pressure
    )

    actual = GetMoistAirVolume(temperature, humidity_ratio, pressure)

    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0.0)


@pytest.mark.parametrize(
    "temperature, pressure",
    [
        (-40.0, 80000.0),
        (0.0, 101325.0),
        (25.0, 101325.0),
        (50.0, 120000.0),
    ],
)
def test_dry_air_volume(temperature, pressure):
    expected = 287.042 * (temperature + 273.15) / pressure

    actual = GetMoistAirVolume(temperature, 0.0, pressure)

    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=0.0)


@pytest.mark.parametrize("humidity_ratio", [0.0, 1e-12, 5e-8, 1e-7])
def test_minimum_humidity_ratio_bound(humidity_ratio):
    actual = GetMoistAirVolume(25.0, humidity_ratio, 101325.0)
    at_minimum = GetMoistAirVolume(25.0, 1e-7, 101325.0)

    np.testing.assert_equal(actual, at_minimum)


@pytest.mark.parametrize(
    "temperature, pressure, low_ratio, high_ratio",
    [
        (10.0, 101325.0, 0.001, 0.005),
        (25.0, 101325.0, 0.005, 0.015),
        (40.0, 80000.0, 0.010, 0.040),
    ],
)
def test_water_vapor_contribution(temperature, pressure, low_ratio, high_ratio):
    low_volume = GetMoistAirVolume(temperature, low_ratio, pressure)
    high_volume = GetMoistAirVolume(temperature, high_ratio, pressure)

    expected_increase = (
        461.525 * (temperature + 273.15) * (high_ratio - low_ratio) / pressure
    )

    np.testing.assert_allclose(
        high_volume - low_volume, expected_increase, rtol=2e-6, atol=0.0
    )


def test_volume_inversely_proportional_to_pressure():
    volume_low = GetMoistAirVolume(25.0, 0.010, 80000.0)
    volume_high = GetMoistAirVolume(25.0, 0.010, 120000.0)

    np.testing.assert_allclose(
        volume_low / volume_high, 120000.0 / 80000.0, rtol=1e-12
    )


def test_volume_proportional_to_absolute_temperature():
    volume_cold = GetMoistAirVolume(10.0, 0.005, 101325.0)
    volume_hot = GetMoistAirVolume(40.0, 0.005, 101325.0)

    np.testing.assert_allclose(
        volume_hot / volume_cold, 313.15 / 283.15, rtol=1e-12
    )


@pytest.mark.parametrize("humidity_ratio", [-1e-12, -1e-7, -0.001, -1.0])
def test_negative_humidity_ratio_raises_value_error(humidity_ratio):
    with pytest.raises(ValueError):
        GetMoistAirVolume(25.0, humidity_ratio, 101325.0)
