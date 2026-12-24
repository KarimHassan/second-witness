# generated: astra / undocumented / pw-floor
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _reference_pw(temp_air, relative_humidity):
    """Gueymard (1994) precipitable water in cm, with a 0.1 cm floor."""
    temperature = np.asarray(temp_air, dtype=float) + 273.15
    theta = temperature / 273.15
    x = 100.0 / temperature

    saturation_pressure = np.exp(
        22.330 - x * (49.140 + 10.922 * x) - 0.39015 / x
    )
    vapor_pressure = saturation_pressure * np.asarray(relative_humidity) / 100.0
    vapor_density = 216.7 * vapor_pressure / temperature
    scale_height = (
        0.4976
        + 1.5265 * theta
        + np.exp(theta * (13.6897 - 14.9188 * theta**2))
    )
    return np.maximum(0.1, vapor_density * scale_height / 10.0)


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-30.0, 10.0),
        (-20.0, 100.0),
        (-5.0, 75.0),
        (0.0, 50.0),
        (10.0, 25.0),
        (20.0, 50.0),
        (25.0, 60.0),
        (30.0, 80.0),
        (35.0, 100.0),
        (40.0, 15.0),
        (45.0, 90.0),
    ],
)
def test_gueymard94_pw_scalar(temp_air, relative_humidity):
    expected = _reference_pw(temp_air, relative_humidity)
    actual = gueymard94_pw(temp_air, relative_humidity)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("temp_air", [-30.0, 0.0, 20.0, 40.0])
def test_gueymard94_pw_zero_humidity(temp_air):
    assert gueymard94_pw(temp_air, 0.0) == pytest.approx(0.1)


def test_gueymard94_pw_minimum_threshold():
    temp_air = 20.0
    saturated_pw = _reference_pw(temp_air, 100.0)
    threshold_rh = 100.0 * 0.1 / saturated_pw
    humidity = threshold_rh * np.array([0.5, 0.999, 1.0, 1.001, 2.0])
    expected = np.array([0.1, 0.1, 0.1, 0.1001, 0.2])

    actual = gueymard94_pw(temp_air, humidity)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_gueymard94_pw_humidity_proportionality():
    humidity = np.array([20.0, 40.0, 60.0, 80.0, 100.0])
    actual = gueymard94_pw(25.0, humidity)

    assert np.all(actual > 0.1)
    np.testing.assert_allclose(
        actual, actual[-1] * humidity / 100.0, rtol=1e-12
    )


def test_gueymard94_pw_increases_with_temperature():
    temperatures = np.array([-10.0, 0.0, 10.0, 20.0, 30.0, 40.0])
    actual = gueymard94_pw(temperatures, 80.0)

    assert np.all(np.diff(actual) > 0.0)


def test_gueymard94_pw_paired_arrays():
    temperatures = np.array([-30.0, -10.0, 0.0, 15.0, 25.0, 35.0])
    humidity = np.array([5.0, 90.0, 0.0, 45.0, 70.0, 100.0])
    expected = _reference_pw(temperatures, humidity)

    actual = gueymard94_pw(temperatures, humidity)

    assert actual.shape == temperatures.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_gueymard94_pw_broadcasting():
    temperatures = np.array([[-20.0], [0.0], [20.0], [40.0]])
    humidity = np.array([0.0, 1.0, 25.0, 50.0, 100.0])
    expected = _reference_pw(temperatures, humidity)

    actual = gueymard94_pw(temperatures, humidity)

    assert actual.shape == (4, 5)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_gueymard94_pw_nan_propagation():
    temperatures = np.array([np.nan, 20.0, np.nan, 25.0])
    humidity = np.array([50.0, np.nan, np.nan, 60.0])
    expected = np.array([np.nan, np.nan, np.nan, _reference_pw(25.0, 60.0)])

    actual = gueymard94_pw(temperatures, humidity)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True
    )
