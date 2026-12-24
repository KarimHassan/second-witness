# generated: astra / informed / pw-floor
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _expected_pw(temp_air, relative_humidity):
    temperature = temp_air + 273.15  # T = temperature in Celsius + 273.15 K
    theta = temperature / 273.15  # Dimensionless temperature ratio
    humidity = relative_humidity / 100.0  # Convert percent to fraction

    # H_v = 0.4976 + 1.5265(T/273.15) + exp(13.6897(T/273.15) - 14.9188(T/273.15)^3)
    height = 0.4976 + 1.5265 * theta + np.exp(
        theta * (13.6897 - 14.9188 * theta**2)
    )

    # e_s = exp(22.330 - 4914/T - 109220/T^2 - 0.0039015T)
    pressure = np.exp(
        22.330
        - 4914.0 / temperature
        - 109220.0 / temperature**2
        - 0.0039015 * temperature
    )

    # rho_v = 216.7 * (RH/100) * e_s / T, in g/m^3
    density = 216.7 * humidity * pressure / temperature

    # Pw = 0.1 * H_v * rho_v, in cm
    return 0.1 * height * density


@pytest.mark.parametrize(
    "temp_air, relative_humidity",
    [
        (-20.0, 50.0),
        (0.0, 100.0),
        (10.0, 75.0),
        (20.0, 50.0),
        (25.0, 60.0),
        (30.0, 80.0),
        (40.0, 100.0),
    ],
)
def test_precipitable_water_matches_documented_equation(
    temp_air, relative_humidity
):
    expected = _expected_pw(temp_air, relative_humidity)  # 0.1 * H_v * rho_v
    actual = gueymard94_pw(temp_air, relative_humidity)
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("temp_air", [-20.0, 0.0, 20.0, 40.0])
def test_zero_relative_humidity(temp_air):
    expected = 0.0  # rho_v = 216.7 * 0 * e_s / T = 0, so Pw = 0
    assert gueymard94_pw(temp_air, 0.0) == expected


def test_low_nonzero_relative_humidity():
    expected = _expected_pw(0.0, 1.0)  # 0.1 * H_v * 216.7 * 0.01 * e_s / 273.15
    assert 0.0 < expected < 0.1
    assert gueymard94_pw(0.0, 1.0) == pytest.approx(expected, rel=1e-12)


def test_precipitable_water_above_point_one_cm():
    expected = _expected_pw(20.0, 50.0)  # 0.1 * H_v * 216.7 * 0.5 * e_s / 293.15
    assert expected > 0.1
    assert gueymard94_pw(20.0, 50.0) == pytest.approx(expected, rel=1e-12)


def test_precipitable_water_proportional_to_relative_humidity():
    saturated = _expected_pw(25.0, 100.0)  # 0.1 * H_v * 216.7 * e_s / 298.15
    humidity = np.array([0.0, 1.0, 25.0, 50.0, 75.0, 100.0])
    expected = saturated * humidity / 100.0  # Pw(RH) = Pw(100%) * RH / 100
    actual = gueymard94_pw(25.0, humidity)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_temperature_array():
    temperatures = np.array([-20.0, -5.0, 0.0, 15.0, 25.0, 35.0])
    expected = _expected_pw(temperatures, 60.0)  # 0.1 * H_v(T) * 216.7 * 0.6 * e_s(T) / T
    actual = gueymard94_pw(temperatures, 60.0)
    assert actual.shape == temperatures.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_temperature_and_humidity_arrays():
    temperatures = np.array([-10.0, 0.0, 10.0, 20.0, 30.0, 40.0])
    humidity = np.array([1.0, 5.0, 25.0, 50.0, 75.0, 100.0])
    expected = _expected_pw(temperatures, humidity)  # 0.1 * H_v(T) * rho_v(T, RH)
    actual = gueymard94_pw(temperatures, humidity)
    assert actual.shape == temperatures.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_broadcast_temperature_and_humidity():
    temperatures = np.array([0.0, 20.0, 35.0])[:, np.newaxis]
    humidity = np.array([0.0, 1.0, 50.0, 100.0])
    expected = _expected_pw(temperatures, humidity)  # Pw[i,j] = 0.1 * H_v(T_i) * rho_v(T_i, RH_j)
    actual = gueymard94_pw(temperatures, humidity)
    assert actual.shape == (3, 4)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
