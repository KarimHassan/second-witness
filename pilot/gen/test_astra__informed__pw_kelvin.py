# generated: astra / informed / pw-kelvin
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def test_freezing_point_saturated_air():
    # T = 0 + 273.15 = 273.15 K, theta = 1, RH = 100/100 = 1.
    height = 0.4976 + 1.5265 + np.exp(-1.2291)
    # es = exp(22.330 - 49.140/2.7315 - 10.922/2.7315² - 0.39015*2.7315).
    pressure = np.exp(
        22.330 - 49.140 / 2.7315 - 10.922 / 2.7315**2 - 0.39015 * 2.7315
    )
    # Pw = 0.1 * Hv * (216.7 * 1 * es / 273.15).
    expected = 0.1 * height * 216.7 * pressure / 273.15

    assert gueymard94_pw(0.0, 100.0) == pytest.approx(expected, rel=1e-12)


def test_moderate_temperature_and_humidity():
    # T = 20 + 273.15 = 293.15 K, RH = 50/100 = 0.5.
    theta = 293.15 / 273.15
    # Hv = 0.4976 + 1.5265*theta + exp(13.6897*theta - 14.9188*theta³).
    height = 0.4976 + 1.5265 * theta + np.exp(
        13.6897 * theta - 14.9188 * theta**3
    )
    # es = exp(22.330 - 49.140/2.9315 - 10.922/2.9315² - 0.39015*2.9315).
    pressure = np.exp(
        22.330 - 49.140 / 2.9315 - 10.922 / 2.9315**2 - 0.39015 * 2.9315
    )
    # Pw = 0.1 * Hv * (216.7 * 0.5 * es / 293.15).
    expected = 0.1 * height * 216.7 * 0.5 * pressure / 293.15

    assert gueymard94_pw(20.0, 50.0) == pytest.approx(expected, rel=1e-12)


def test_warm_humid_air():
    # T = 26.85 + 273.15 = 300 K, RH = 80/100 = 0.8.
    theta = 300.0 / 273.15
    # Hv = 0.4976 + 1.5265*theta + exp(13.6897*theta - 14.9188*theta³).
    height = 0.4976 + 1.5265 * theta + np.exp(
        13.6897 * theta - 14.9188 * theta**3
    )
    # es = exp(22.330 - 49.140/3 - 10.922/9 - 0.39015*3).
    pressure = np.exp(4.77955 - 10.922 / 9.0)
    # Pw = 0.1 * Hv * (216.7 * 0.8 * es / 300).
    expected = 0.1 * height * 216.7 * 0.8 * pressure / 300.0

    assert gueymard94_pw(26.85, 80.0) == pytest.approx(expected, rel=1e-12)


def test_subfreezing_air():
    # T = -23.15 + 273.15 = 250 K, RH = 60/100 = 0.6.
    theta = 250.0 / 273.15
    # Hv = 0.4976 + 1.5265*theta + exp(13.6897*theta - 14.9188*theta³).
    height = 0.4976 + 1.5265 * theta + np.exp(
        13.6897 * theta - 14.9188 * theta**3
    )
    # es = exp(22.330 - 49.140*0.4 - 10.922*0.16 - 0.39015*2.5).
    pressure = np.exp(-0.048895)
    # Pw = 0.1 * Hv * (216.7 * 0.6 * es / 250).
    expected = 0.1 * height * 216.7 * 0.6 * pressure / 250.0

    assert gueymard94_pw(-23.15, 60.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("temp_air", [-20.0, 0.0, 20.0, 40.0])
def test_zero_relative_humidity(temp_air):
    # RH = 0/100 = 0, so rho_v = 216.7*0*es/T = 0 and Pw = 0.1*Hv*0 = 0.
    expected = 0.0

    assert gueymard94_pw(temp_air, 0.0) == pytest.approx(expected, abs=1e-15)


def test_low_positive_relative_humidity():
    # T = 0 + 273.15 = 273.15 K, theta = 1, RH = 1/100 = 0.01.
    height = 2.0241 + np.exp(-1.2291)
    # es = exp(22.330 - 49.140/2.7315 - 10.922/2.7315² - 0.39015*2.7315).
    pressure = np.exp(
        22.330 - 49.140 / 2.7315 - 10.922 / 2.7315**2 - 0.39015 * 2.7315
    )
    # Pw = 0.1 * Hv * (216.7 * 0.01 * es / 273.15).
    expected = 0.1 * height * 216.7 * 0.01 * pressure / 273.15

    assert gueymard94_pw(0.0, 1.0) == pytest.approx(expected, rel=1e-12)


def test_relative_humidity_array():
    humidity = np.array([0.0, 1.0, 25.0, 50.0, 75.0, 100.0])

    # T = 26.85 + 273.15 = 300 K, theta = 300/273.15.
    theta = 300.0 / 273.15
    # Hv = 0.4976 + 1.5265*theta + exp(13.6897*theta - 14.9188*theta³).
    height = 0.4976 + 1.5265 * theta + np.exp(
        13.6897 * theta - 14.9188 * theta**3
    )
    # es = exp(22.330 - 49.140/3 - 10.922/9 - 0.39015*3).
    pressure = np.exp(4.77955 - 10.922 / 9.0)
    # At saturation, Pw = 0.1 * Hv * (216.7 * es / 300).
    saturated_pw = 0.1 * height * 216.7 * pressure / 300.0
    # Pw = saturated_pw * RH/100 for each humidity percentage.
    expected = saturated_pw * np.array([0.0, 0.01, 0.25, 0.5, 0.75, 1.0])

    actual = gueymard94_pw(26.85, humidity)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


def test_temperature_and_humidity_broadcasting():
    temperatures = np.array([[-23.15], [0.0], [26.85]])
    humidities = np.array([25.0, 50.0, 100.0])

    # Celsius + 273.15 gives absolute temperatures of 250, 273.15 and 300 K.
    kelvin = np.array([[250.0], [273.15], [300.0]])
    theta = kelvin / 273.15
    # Hv = 0.4976 + 1.5265*theta + exp(theta*(13.6897 - 14.9188*theta²)).
    height = 0.4976 + 1.5265 * theta + np.exp(
        theta * (13.6897 - 14.9188 * theta**2)
    )
    # For x = T/100, es = exp(22.330 - (49.140 + 10.922/x)/x - 0.39015*x).
    x = kelvin / 100.0
    pressure = np.exp(22.330 - (49.140 + 10.922 / x) / x - 0.39015 * x)
    # rho_v = 216.7 * es/T * [25/100, 50/100, 100/100].
    density = 216.7 * pressure / kelvin * np.array([0.25, 0.5, 1.0])
    # Pw = 0.1 * Hv * rho_v for every temperature-humidity combination.
    expected = 0.1 * height * density

    actual = gueymard94_pw(temperatures, humidities)

    assert actual.shape == (3, 3)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
