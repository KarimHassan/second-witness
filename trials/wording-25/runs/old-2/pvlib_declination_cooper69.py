import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69

# delta [deg] = 23.45 * sin(2*pi*(n + 284)/365), returned in radians
AMPLITUDE = 23.45 * np.pi / 180  # = 0.409279709... rad
ATOL = 1e-10


@pytest.mark.parametrize("day, expected_deg", [
    # n=81: (81+284)/365 = 1 -> sin(2*pi) = 0
    (81, 0.0),
    # n=172.25: (172.25+284)/365 = 1.25 -> sin = 1
    (172.25, 23.45),
    # n=263.5: (263.5+284)/365 = 1.5 -> sin = 0
    (263.5, 0.0),
    # n=354.75: (354.75+284)/365 = 1.75 -> sin = -1
    (354.75, -23.45),
])
def test_quarter_points(day, expected_deg):
    result = declination_cooper69(day)
    assert result == pytest.approx(expected_deg * np.pi / 180, abs=ATOL)


@pytest.mark.parametrize("day, numerator", [
    (1, 285),    # 1 + 284 = 285
    (45, 329),   # 45 + 284 = 329
    (100, 384),  # 100 + 284 = 384
    (172, 456),  # 172 + 284 = 456
    (264, 548),  # 264 + 284 = 548
    (355, 639),  # 355 + 284 = 639
    (365, 649),  # 365 + 284 = 649
])
def test_integer_days(day, numerator):
    # 23.45 deg in rad * sin(2*pi*numerator/365)
    expected = AMPLITUDE * np.sin(2 * np.pi * numerator / 365)
    assert declination_cooper69(day) == pytest.approx(expected, abs=ATOL)


def test_january_first_numeric_value():
    # 2*pi*285/365 = 4.906 rad; sin = -0.98129; * 23.45 = -23.0116 deg
    result = np.rad2deg(declination_cooper69(1))
    assert result == pytest.approx(-23.0116, abs=1e-3)


def test_returns_radians_not_degrees():
    # peak is 23.45 deg = 0.40928 rad
    result = declination_cooper69(172.25)
    assert result == pytest.approx(0.40928, abs=1e-5)


def test_array_input():
    days = np.array([81.0, 172.25, 263.5, 354.75])
    # sin of 2*pi, 2.5*pi, 3*pi, 3.5*pi = 0, 1, 0, -1
    expected = AMPLITUDE * np.array([0.0, 1.0, 0.0, -1.0])
    result = declination_cooper69(days)
    assert result.shape == days.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=ATOL)


def test_full_year_matches_equation():
    days = np.arange(1, 366)
    expected = AMPLITUDE * np.sin(2 * np.pi * (days + 284) / 365)
    np.testing.assert_allclose(declination_cooper69(days), expected,
                               rtol=0, atol=ATOL)


def test_period_is_365_days():
    days = np.arange(1, 366)
    np.testing.assert_allclose(declination_cooper69(days + 365),
                               declination_cooper69(days),
                               rtol=0, atol=ATOL)


def test_antisymmetric_about_day_81():
    # sin(2*pi*(365 + k)/365) = -sin(2*pi*(365 - k)/365)
    k = np.arange(0, 81)
    np.testing.assert_allclose(declination_cooper69(81 + k),
                               -declination_cooper69(81 - k),
                               rtol=0, atol=ATOL)


# LOOKS WRONG: the sine form (n+284) is stated equal to the cosine form -cos(2*pi*(n+10)/365), but these are not identical; expected "approximately equal" or n+283.75 in the sine form, since -cos(2*pi*(n+10)/365) = sin(2*pi*(n+283.75)/365), a difference of up to about 0.10 degrees.
