# generated: astra / code-visible / pw-kelvin
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _reference_pw(temp_air, relative_humidity):
    """Evaluate the documented Gueymard equations in physical units."""
    temperature_k = np.asarray(temp_air, dtype=float) + 273.15
    humidity_fraction = np.asarray(relative_humidity, dtype=float) / 100.0

    theta = temperature_k / 273.15
    scale_height_km = (
        0.4976
        + 1.5265 * theta
        + np.exp(theta * (13.6897 - 14.9188 * theta**2))
    )

    x = 100.0 / temperature_k
    saturation_pressure_mb = np.exp(
        22.330 - x * (49.140 + 10.922 * x) - 0.39015 / x
    )
    vapor_pressure_mb = humidity_fraction * saturation_pressure_mb
    vapor_density_g_m3 = 216.7 * vapor_pressure_mb / temperature_k
    water_cm = scale_height_km * vapor_density_g_m3 / 10.0

    return np.maximum(water_cm, 0.1)


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-20.0, 100.0),
        (-10.0, 75.0),
        (0.0, 100.0),
        (5.0, 50.0),
        (15.0, 80.0),
        (20.0, 50.0),
        (25.0, 60.0),
        (30.0, 75.0),
        (35.0, 100.0),
        (40.0, 10.0),
        (45.0, 95.0),
        (23.75, 63.25),
    ],
)
def test_scalar_matches_documented_equations(temp_air, relative_humidity):
    expected = _reference_pw(temp_air, relative_humidity)
    actual = gueymard94_pw(temp_air, relative_humidity)

    assert np.ndim(actual) == 0
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("temp_air", [-40.0, -10.0, 0.0, 20.0, 50.0])
def test_zero_humidity_returns_minimum(temp_air):
    assert gueymard94_pw(temp_air, 0.0) == 0.1


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-40.0, 10.0),
        (-20.0, 1.0),
        (0.0, 5.0),
        (20.0, 1.0),
        (40.0, 0.1),
    ],
)
def test_small_positive_water_content_is_floored(temp_air, relative_humidity):
    assert _reference_pw(temp_air, relative_humidity) == 0.1
    assert gueymard94_pw(temp_air, relative_humidity) == 0.1


def test_minimum_transition():
    temp_air = 25.0
    saturated_pw = _reference_pw(temp_air, 100.0)
    threshold_rh = 100.0 * 0.1 / saturated_pw
    humidity = threshold_rh * np.array([0.99, 1.0, 1.01])

    actual = gueymard94_pw(temp_air, humidity)

    np.testing.assert_allclose(
        actual, [0.1, 0.1, 0.101], rtol=1e-12, atol=1e-14
    )


def test_humidity_is_linear_above_minimum():
    humidity = np.array([10.0, 25.0, 50.0, 75.0, 100.0])
    actual = gueymard94_pw(25.0, humidity)

    assert np.all(actual > 0.1)
    np.testing.assert_allclose(
        actual, actual[-1] * humidity / 100.0, rtol=1e-12
    )


def test_paired_array_inputs():
    temperatures = np.array([-30.0, -5.0, 0.0, 12.5, 25.0, 38.0])
    humidities = np.array([0.0, 35.0, 100.0, 72.5, 50.0, 90.0])

    actual = gueymard94_pw(temperatures, humidities)
    expected = _reference_pw(temperatures, humidities)

    assert actual.shape == temperatures.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_broadcast_temperature_and_humidity():
    temperatures = np.array([[-15.0], [0.0], [20.0], [35.0]])
    humidities = np.array([0.0, 1.0, 25.0, 50.0, 100.0])

    actual = gueymard94_pw(temperatures, humidities)
    expected = _reference_pw(temperatures, humidities)

    assert actual.shape == (4, 5)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_integer_temperature_array_with_scalar_humidity():
    temperatures = np.array([-10, 0, 10, 20, 30, 40])
    actual = gueymard94_pw(temperatures, 60)
    expected = _reference_pw(temperatures, 60)

    assert actual.shape == temperatures.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (np.nan, 50.0),
        (20.0, np.nan),
        (np.nan, np.nan),
        (np.nan, 0.0),
    ],
)
def test_nan_inputs_propagate(temp_air, relative_humidity):
    assert np.isnan(gueymard94_pw(temp_air, relative_humidity))


def test_nan_propagation_is_elementwise():
    temperatures = np.array([20.0, np.nan, 30.0, 10.0])
    humidities = np.array([0.0, 50.0, np.nan, 75.0])

    actual = gueymard94_pw(temperatures, humidities)

    np.testing.assert_array_equal(
        np.isnan(actual), [False, True, True, False]
    )
    assert actual[0] == 0.1
    assert actual[3] == pytest.approx(gueymard94_pw(10.0, 75.0), rel=1e-12)
