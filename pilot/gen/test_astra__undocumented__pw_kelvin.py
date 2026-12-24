# generated: astra / undocumented / pw-kelvin
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _reference_pw(temp_air, relative_humidity):
    """Evaluate the Gueymard (1994) equation using absolute temperature."""
    kelvin = np.asarray(temp_air, dtype=float) + 273.15
    theta = kelvin / 273.15
    scale_height = (
        0.4976
        + 1.5265 * theta
        + np.exp(theta * (13.6897 - 14.9188 * theta**2))
    )
    saturation_pressure = np.exp(
        22.330
        - 4914.0 / kelvin
        - 109220.0 / kelvin**2
        - 0.0039015 * kelvin
    )
    vapor_density = 216.7 * saturation_pressure / kelvin
    humidity_fraction = np.asarray(relative_humidity, dtype=float) / 100.0
    return np.maximum(0.1, scale_height * vapor_density * humidity_fraction / 10.0)


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-20.0, 100.0),
        (-10.0, 80.0),
        (0.0, 100.0),
        (10.0, 50.0),
        (20.0, 65.0),
        (25.0, 50.0),
        (30.0, 90.0),
        (40.0, 25.0),
        (50.0, 100.0),
    ],
)
def test_gueymard94_pw_scalar(temp_air, relative_humidity):
    expected = _reference_pw(temp_air, relative_humidity)
    actual = gueymard94_pw(temp_air, relative_humidity)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_gueymard94_pw_freezing_point_saturated():
    # At 0 degrees Celsius, absolute temperature is 273.15 K and theta is 1.
    scale_height = 2.0241 + np.exp(-1.2291)
    saturation_pressure = np.exp(
        22.330
        - 49.140 * (100.0 / 273.15)
        - 10.922 * (100.0 / 273.15) ** 2
        - 0.39015 * 2.7315
    )
    expected = 0.1 * scale_height * 216.7 * saturation_pressure / 273.15
    np.testing.assert_allclose(
        gueymard94_pw(0.0, 100.0), expected, rtol=1e-12
    )


@pytest.mark.parametrize("temp_air", [-40.0, -10.0, 0.0, 20.0, 50.0])
def test_gueymard94_pw_zero_humidity(temp_air):
    assert gueymard94_pw(temp_air, 0.0) == 0.1


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-40.0, 100.0),
        (-20.0, 5.0),
        (0.0, 1.0),
        (25.0, 0.1),
        (50.0, 0.01),
    ],
)
def test_gueymard94_pw_minimum(temp_air, relative_humidity):
    assert gueymard94_pw(temp_air, relative_humidity) == 0.1


def test_gueymard94_pw_floor_transition():
    temp_air = 25.0
    saturated_pw = _reference_pw(temp_air, 100.0)
    threshold_rh = 100.0 * 0.1 / saturated_pw
    humidity = threshold_rh * np.array([0.5, 0.999, 1.0, 1.001, 2.0])
    expected = np.array([0.1, 0.1, 0.1, 0.1001, 0.2])
    actual = gueymard94_pw(temp_air, humidity)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_gueymard94_pw_humidity_proportionality():
    humidity = np.array([25.0, 50.0, 75.0, 100.0])
    actual = gueymard94_pw(30.0, humidity)
    assert actual[0] > 0.1
    np.testing.assert_allclose(
        actual, actual[-1] * humidity / 100.0, rtol=1e-12
    )


def test_gueymard94_pw_paired_arrays():
    temperature = np.array([-30.0, -5.0, 0.0, 15.0, 25.0, 35.0, 45.0])
    humidity = np.array([10.0, 90.0, 100.0, 55.0, 70.0, 30.0, 85.0])
    expected = _reference_pw(temperature, humidity)
    actual = gueymard94_pw(temperature, humidity)
    assert actual.shape == temperature.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_gueymard94_pw_broadcasting():
    temperature = np.array([-20.0, 0.0, 20.0, 40.0])[:, None]
    humidity = np.array([0.0, 10.0, 50.0, 75.0, 100.0])
    expected = _reference_pw(temperature, humidity)
    actual = gueymard94_pw(temperature, humidity)
    assert actual.shape == (4, 5)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_gueymard94_pw_nan_propagation():
    temperature = np.array([np.nan, 20.0, np.nan, 25.0])
    humidity = np.array([50.0, np.nan, np.nan, 0.0])
    expected = np.array([np.nan, np.nan, np.nan, 0.1])
    actual = gueymard94_pw(temperature, humidity)
    np.testing.assert_array_equal(actual, expected)
