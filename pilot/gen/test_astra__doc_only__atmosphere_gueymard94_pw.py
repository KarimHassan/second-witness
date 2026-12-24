# generated: astra / doc-only / atmosphere.gueymard94_pw
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


# T = temp_air + 273.15, RH = relative_humidity / 100
# x = T / 273.15, y = 100 / T
# Hv = 0.4976 + 1.5265*x + exp(13.6897*x - 14.9188*x**3)
# es = exp(22.330 - 49.140*y - 10.922*y**2 - 0.39015/y)
# rho_v = 216.7 * RH * es / T
# Pw = 0.1 * Hv * rho_v
# Intermediate values in comments are rounded for readability.


@pytest.mark.parametrize(
    "temp_air, relative_humidity, expected",
    [
        # T = 253.15 K, RH = 0.80
        # 0.1 * 4.163633848934 * (216.7 * 0.80 * 1.254350714303 / 253.15)
        (-20.0, 80.0, 0.3576534993312136),
        # T = 273.15 K, RH = 1.00
        # Hv = 0.4976 + 1.5265 + exp(13.6897 - 14.9188)
        # 0.1 * 2.316655759415 * (216.7 * 1.00 * 6.112459424962 / 273.15)
        (0.0, 100.0, 1.1234020210629532),
        # T = 288.15 K, RH = 0.60
        # 0.1 * 2.154229843689 * (216.7 * 0.60 * 17.060117043107 / 288.15)
        (15.0, 60.0, 1.6583094754489247),
        # T = 293.15 K, RH = 0.50
        # 0.1 * 2.159397227877 * (216.7 * 0.50 * 23.396668777552 / 293.15)
        (20.0, 50.0, 1.8673493874031726),
        # T = 298.15 K, RH = 0.50
        # 0.1 * 2.175388551154 * (216.7 * 0.50 * 31.704818757189 / 298.15)
        (25.0, 50.0, 2.506433666582513),
        # T = 308.15 K, RH = 0.90
        # 0.1 * 2.222236511607 * (216.7 * 0.90 * 56.303786249721 / 308.15)
        (35.0, 90.0, 7.918941382875134),
        # T = 313.15 K, RH = 1.00
        # 0.1 * 2.248770640010 * (216.7 * 1.00 * 73.870258412129 / 313.15)
        (40.0, 100.0, 11.495325574906788),
    ],
)
def test_gueymard94_pw_documented_equation(
    temp_air, relative_humidity, expected
):
    actual = gueymard94_pw(temp_air, relative_humidity)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_gueymard94_pw_zero_relative_humidity():
    # T = 293.15 K, RH = 0 / 100 = 0
    # 0.1 * 2.159397227877 * (216.7 * 0 * 23.396668777552 / 293.15) = 0
    expected = 0.0
    assert gueymard94_pw(20.0, 0.0) == expected


def test_gueymard94_pw_low_relative_humidity():
    # T = 293.15 K, RH = 1 / 100 = 0.01
    # 0.1 * 2.159397227877 * (216.7 * 0.01 * 23.396668777552 / 293.15)
    expected = 0.03734698774806345
    actual = gueymard94_pw(20.0, 1.0)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_gueymard94_pw_relative_humidity_array():
    # At 293.15 K, Pw at saturation is
    # 0.1 * 2.159397227877 * (216.7 * 1.00 * 23.396668777552 / 293.15)
    # = 3.734698774806345 cm. Pw scales linearly with RH.
    relative_humidity = np.array([10.0, 25.0, 50.0, 75.0, 100.0])
    expected = np.array([
        0.3734698774806345,  # 3.734698774806345 * 10 / 100
        0.9336746937015863,  # 3.734698774806345 * 25 / 100
        1.8673493874031726,  # 3.734698774806345 * 50 / 100
        2.801024081104759,   # 3.734698774806345 * 75 / 100
        3.734698774806345,   # 3.734698774806345 * 100 / 100
    ])
    actual = gueymard94_pw(20.0, relative_humidity)
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_gueymard94_pw_paired_arrays():
    temp_air = np.array([-20.0, 0.0, 15.0, 25.0, 35.0, 40.0])
    relative_humidity = np.array([80.0, 100.0, 60.0, 50.0, 90.0, 100.0])
    expected = np.array([
        0.3576534993312136,  # 0.1 * 4.163633848934 * 0.858993639469
        1.1234020210629532,  # 0.1 * 2.316655759415 * 4.849240188135
        1.6583094754489247,  # 0.1 * 2.154229843689 * 7.697922672028
        2.506433666582513,   # 0.1 * 2.175388551154 * 11.521774651489
        7.918941382875134,   # 0.1 * 2.222236511607 * 35.635007081886
        11.495325574906788,  # 0.1 * 2.248770640010 * 51.118266000027
    ])
    actual = gueymard94_pw(temp_air, relative_humidity)
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
