import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69

# Expected values use the sine form (Cooper 1969; Duffie & Beckman eq. 1.6.1a):
#   delta_deg = 23.45 * sin(2*pi*(n + 284)/365), then converted to radians.
TOL = 1e-6


@pytest.mark.parametrize("day, expected", [
    # n=1: 285/365*360 = 281.0959 deg; 23.45*sin = -23.0116 deg = -0.40163 rad
    (1, np.deg2rad(23.45 * np.sin(2 * np.pi * 285 / 365))),
    # n=81: 81+284 = 365; sin(2*pi) = 0
    (81, 0.0),
    # n=172: 456-365 = 91; 89.7534 deg; 23.44978 deg = 0.40928 rad
    (172, np.deg2rad(23.45 * np.sin(2 * np.pi * 91 / 365))),
    # n=264: 548-365 = 183; 180.4932 deg; -0.2018 deg = -0.003523 rad
    (264, np.deg2rad(23.45 * np.sin(2 * np.pi * 183 / 365))),
    # n=355: 639-365 = 274; 270.2466 deg; -23.44978 deg = -0.40928 rad
    (355, np.deg2rad(23.45 * np.sin(2 * np.pi * 274 / 365))),
])
def test_known_days(day, expected):
    assert declination_cooper69(day) == pytest.approx(expected, abs=TOL)


def test_returns_radians_not_degrees():
    # June solstice: 23.44978 deg * pi/180 = 0.409276 rad
    assert declination_cooper69(172) == pytest.approx(0.409276, abs=1e-5)


def test_array_input():
    days = np.array([1, 81, 172, 355])
    # 23.45 * sin(2*pi*(n+284)/365) in degrees, converted to radians
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi * (days + 284) / 365))
    result = declination_cooper69(days)
    assert result.shape == days.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=TOL)


def test_full_year_matches_equation():
    days = np.arange(1, 366)
    # sine form of the documented equation, degrees converted to radians
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi * (days + 284) / 365))
    np.testing.assert_allclose(declination_cooper69(days), expected,
                               rtol=0, atol=TOL)


def test_amplitude():
    result = declination_cooper69(np.arange(1, 366))
    # 23.45 deg * pi/180 = 0.409280 rad is the bound
    limit = 23.45 * np.pi / 180
    assert np.all(np.abs(result) <= limit + 1e-12)
    # nearest integer days to the extremes are within 0.25 day of the peak
    assert result.max() == pytest.approx(limit, abs=1e-5)
    assert result.min() == pytest.approx(-limit, abs=1e-5)


def test_period_is_365_days():
    days = np.array([1, 100, 200, 300])
    # sin((n+365+284)*2*pi/365) = sin((n+284)*2*pi/365 + 2*pi)
    np.testing.assert_allclose(declination_cooper69(days + 365),
                               declination_cooper69(days),
                               rtol=0, atol=1e-12)


# LOOKS WRONG: the sine form (n+284) is stated equal to -23.45 cos(2*pi/365*(n+10)), but I would expect "approximately equal" or n+283.75 in the sine form, because they differ by a 0.25-day phase, up to about 0.10 degrees (at n=81 sine gives 0, cosine gives -0.101 degrees).
