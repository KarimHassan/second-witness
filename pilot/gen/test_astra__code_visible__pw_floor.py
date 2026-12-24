# generated: astra / code-visible / pw-floor
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _reference_pw(temp_air, relative_humidity):
    """Evaluate the documented equations separately in their physical units."""
    temperature_k = np.asarray(temp_air, dtype=float) + 273.15
    humidity_fraction = np.asarray(relative_humidity, dtype=float) / 100.0

    x = temperature_k / 100.0
    saturation_pressure = np.exp(
        22.330 - 49.140 / x - 10.922 / x**2 - 0.39015 * x
    )
    vapor_density = 216.7 * humidity_fraction * saturation_pressure / temperature_k

    theta = temperature_k / 273.15
    scale_height = (
        0.4976
        + 1.5265 * theta
        + np.exp(theta * (13.6897 - 14.9188 * theta**2))
    )

    return np.maximum(0.1 * scale_height * vapor_density, 0.1)


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-20.0, 80.0),
        (-5.0, 65.0),
        (0.0, 100.0),
        (10.0, 40.0),
        (20.0, 50.0),
        (25.0, 75.0),
        (30.0, 90.0),
        (35.0, 100.0),
        (40.0, 15.0),
    ],
)
def test_scalar_matches_documented_equations(temp_air, relative_humidity):
    expected = _reference_pw(temp_air, relative_humidity)
    actual = gueymard94_pw(temp_air, relative_humidity)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_moderate_precipitable_water():
    pw = gueymard94_pw(20.0, 50.0)
    assert 1.0 < pw < 3.0


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-30.0, 0.0),
        (0.0, 0.0),
        (25.0, 0.0),
        (40.0, 0.0),
        (20.0, 1.0),
        (-20.0, 5.0),
    ],
)
def test_minimum_precipitable_water(temp_air, relative_humidity):
    assert gueymard94_pw(temp_air, relative_humidity) == pytest.approx(0.1)


def test_humidity_proportionality_above_minimum():
    humidity = np.array([20.0, 40.0, 60.0, 80.0, 100.0])
    pw = gueymard94_pw(25.0, humidity)

    assert np.all(pw > 0.1)
    np.testing.assert_allclose(pw / pw[-1], humidity / 100.0, rtol=1e-12)


def test_increases_with_temperature_at_fixed_humidity():
    temperatures = np.array([-5.0, 0.0, 10.0, 20.0, 30.0, 40.0])
    pw = gueymard94_pw(temperatures, 75.0)

    assert np.all(np.diff(pw) > 0.0)


def test_array_inputs_span_minimum_and_normal_conditions():
    temperatures = np.array([-20.0, 0.0, 10.0, 20.0, 30.0, 40.0])
    humidity = np.array([5.0, 0.0, 35.0, 50.0, 80.0, 100.0])

    expected = _reference_pw(temperatures, humidity)
    actual = gueymard94_pw(temperatures, humidity)

    assert actual.shape == temperatures.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_broadcast_temperature_and_humidity():
    temperatures = np.array([[-10.0], [0.0], [20.0], [35.0]])
    humidity = np.array([0.0, 10.0, 50.0, 100.0])

    expected = _reference_pw(temperatures, humidity)
    actual = gueymard94_pw(temperatures, humidity)

    assert actual.shape == (4, 4)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_values_on_both_sides_of_minimum():
    temperature = 20.0
    saturated_pw = _reference_pw(temperature, 100.0)
    threshold_humidity = 100.0 * 0.1 / saturated_pw
    humidity = threshold_humidity * np.array([0.99, 1.0, 1.01])

    actual = gueymard94_pw(temperature, humidity)

    np.testing.assert_allclose(
        actual, [0.1, 0.1, 0.101], rtol=1e-12, atol=1e-14
    )


def test_nan_propagation():
    temperatures = np.array([np.nan, 20.0, np.nan, 25.0])
    humidity = np.array([50.0, np.nan, np.nan, 75.0])

    actual = gueymard94_pw(temperatures, humidity)

    np.testing.assert_array_equal(
        np.isnan(actual), [True, True, True, False]
    )
    assert actual[-1] == pytest.approx(_reference_pw(25.0, 75.0), rel=1e-12)
