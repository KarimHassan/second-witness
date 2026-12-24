import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69

# Documented equation (Duffie & Beckman / Cooper), with the amplitude in degrees:
#   delta_deg = 23.45 * sin(2*pi/365 * (n + 284))
# The function is documented to return radians: delta = delta_deg * pi / 180.
# Amplitude in radians: 23.45 * pi / 180 = 0.409280...
AMPLITUDE = 23.45 * np.pi / 180


def test_zero_at_day_81():
    # 81 + 284 = 365, sin(2*pi) = 0
    assert declination_cooper69(81) == pytest.approx(0.0, abs=1e-12)


def test_zero_at_half_period():
    # 263.5 + 284 = 547.5 = 1.5 * 365, sin(3*pi) = 0
    assert declination_cooper69(263.5) == pytest.approx(0.0, abs=1e-12)


def test_positive_peak():
    # 172.25 + 284 = 456.25 = 1.25 * 365, sin(5*pi/2) = 1
    # expected = +23.45 deg = +0.409280 rad
    assert declination_cooper69(172.25) == pytest.approx(AMPLITUDE, abs=1e-12)


def test_negative_peak():
    # 354.75 + 284 = 638.75 = 1.75 * 365, sin(7*pi/2) = -1
    # expected = -23.45 deg = -0.409280 rad
    assert declination_cooper69(354.75) == pytest.approx(-AMPLITUDE, abs=1e-12)


def test_half_amplitude():
    # n + 284 = 365 * 13/12, so n = 365 * 13/12 - 284
    # sin(2*pi * 13/12) = sin(pi/6) = 0.5
    # expected = 23.45 * 0.5 = 11.725 deg
    n = 365 * 13 / 12 - 284
    assert declination_cooper69(n) == pytest.approx(np.deg2rad(11.725), abs=1e-12)


def test_january_first():
    # 1 + 284 = 285
    # expected = 23.45 * sin(2*pi * 285/365) = about -23.01 deg
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi * 285 / 365))
    result = declination_cooper69(1)
    assert result == pytest.approx(expected, abs=1e-12)
    assert np.rad2deg(result) == pytest.approx(-23.01, abs=0.01)


def test_day_172():
    # 172 + 284 = 456, which is 0.25 day before the peak at 456.25
    # expected = 23.45 * cos(2*pi * 0.25/365) = 23.449783 deg
    expected = np.deg2rad(23.45 * np.cos(2 * np.pi * 0.25 / 365))
    assert declination_cooper69(172) == pytest.approx(expected, abs=1e-12)


def test_day_355():
    # 355 + 284 = 639, which is 0.25 day after the trough at 638.75
    # expected = -23.45 * cos(2*pi * 0.25/365) = -23.449783 deg
    expected = np.deg2rad(-23.45 * np.cos(2 * np.pi * 0.25 / 365))
    assert declination_cooper69(355) == pytest.approx(expected, abs=1e-12)


def test_array_input_full_year():
    n = np.arange(1, 366)
    # expected = 23.45 * sin(2*pi/365 * (n + 284)) deg, converted to radians
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi / 365 * (n + 284)))
    result = declination_cooper69(n)
    assert np.shape(result) == n.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_period_is_365_days():
    n = np.array([1.0, 50.0, 200.0, 300.0])
    # (n + 365 + 284) differs from (n + 284) by one full turn of 2*pi
    np.testing.assert_allclose(declination_cooper69(n + 365),
                               declination_cooper69(n), rtol=0, atol=1e-12)


def test_antisymmetric_about_day_81():
    d = np.array([1.0, 30.0, 91.25, 150.0])
    # n = 81 +/- d gives sin(+/- 2*pi*d/365), which is odd in d
    np.testing.assert_allclose(declination_cooper69(81 + d),
                               -declination_cooper69(81 - d),
                               rtol=0, atol=1e-12)


def test_returns_radians_within_bounds():
    n = np.arange(1, 367)
    # |delta| <= 23.45 * pi / 180 = 0.409280 rad
    assert np.all(np.abs(declination_cooper69(n)) <= AMPLITUDE + 1e-12)


# LOOKS WRONG: the sine and cosine forms are stated to be equal, but -cos(2*pi/365*(n+10)) equals sin(2*pi/365*(n+283.75)), not sin(2*pi/365*(n+284)); the forms differ by a quarter day (up to about 0.1 degree), so they should be described as approximations or use matching offsets.
# LOOKS WRONG: the equation sets delta equal to 23.45*sin(...), which is in degrees, while the return value is stated to be radians; the equation should include the factor pi/180.
