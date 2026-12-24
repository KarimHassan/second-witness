import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69


# Expected values use the sine form, in degrees, converted to radians:
#   delta = 23.45 * sin(2*pi/365 * (n + 284))
ATOL = 1e-7  # radians


@pytest.mark.parametrize("day, expected_deg", [
    # n=1: 285/365 turn = -80/365 turn = -78.904110 deg
    # sin = -0.981306; * 23.45 = -23.011637
    (1, -23.011637),
    # n=17: 301/365 turn = -64/365 turn = -63.123288 deg
    # sin = -0.891981; * 23.45 = -20.916962
    (17, -20.916962),
    # n=81: 365/365 = one full turn; sin = 0
    (81, 0.0),
    # n=172: 456/365 turn -> 91/365 turn = 89.753425 deg
    # sin = 0.999991; * 23.45 = 23.449783
    (172, 23.449783),
    # n=264: 548/365 turn -> 183/365 turn = 180.493151 deg
    # sin = -0.008607; * 23.45 = -0.201834
    (264, -0.201834),
    # n=355: 639/365 turn -> 274/365 turn = 270.246575 deg
    # sin = -0.999991; * 23.45 = -23.449783
    (355, -23.449783),
])
def test_known_days(day, expected_deg):
    # radians = degrees * pi / 180
    expected = expected_deg * np.pi / 180
    assert declination_cooper69(day) == pytest.approx(expected, abs=ATOL)


def test_full_year_array_matches_equation():
    days = np.arange(1, 366)
    # documented sine form, converted from degrees to radians
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi / 365 * (days + 284)))
    result = declination_cooper69(days)
    assert np.shape(result) == days.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_returns_radians():
    result = declination_cooper69(np.arange(1, 366))
    # 23.45 deg = 23.45 * pi / 180 = 0.409280 rad
    assert np.max(np.abs(result)) <= 23.45 * np.pi / 180
    # largest integer-day value is 23.449783 deg = 0.409276 rad
    assert np.max(result) == pytest.approx(23.449783 * np.pi / 180, abs=ATOL)


def test_period_is_365_days():
    days = np.array([1, 50, 100, 200, 300])
    # (n + 365 + 284) adds exactly one full turn to the sine argument
    np.testing.assert_allclose(
        declination_cooper69(days + 365), declination_cooper69(days),
        rtol=0, atol=1e-12)


def test_antisymmetric_about_day_81():
    offsets = np.arange(0, 80)
    # n=81 gives a zero argument (mod 2*pi), and sin(-x) = -sin(x)
    np.testing.assert_allclose(
        declination_cooper69(81 + offsets),
        -declination_cooper69(81 - offsets),
        rtol=0, atol=1e-12)


# LOOKS WRONG: the sine form (n + 284) is stated to equal the cosine form -23.45*cos(2*pi/365*(n + 10)), expected an approximation or n + 284 paired with n + 10.25, because the two are 0.25 day apart and differ by up to about 0.1 degrees.
