import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69


# Documented sine form (Duffie & Beckman), converted from degrees to radians:
# delta = deg2rad(23.45 * sin(2*pi/365 * (n + 284)))


@pytest.mark.parametrize("day, expected_deg", [
    # n=1: angle = 285/365*360 = 281.0959 deg; 23.45*sin = -23.011630
    (1, -23.011630),
    # n=81: angle = 365/365*360 = 360 deg; 23.45*sin = 0
    (81, 0.0),
    # n=172: angle = 91/365*360 = 89.7534 deg (mod 360); 23.45*0.99999074 = 23.449783
    (172, 23.449783),
    # n=264: angle = 183/365*360 = 180.4932 deg; 23.45*(-0.0086069) = -0.201832
    (264, -0.201832),
    # n=355: angle = 274/365*360 = 270.2466 deg; 23.45*(-0.99999074) = -23.449783
    (355, -23.449783),
    # n=365: angle = 284/365*360 = 280.1096 deg; 23.45*(-0.984473) = -23.085895
    (365, -23.085895),
])
def test_known_days(day, expected_deg):
    result = declination_cooper69(day)
    # 2e-7 rad allows for rounding in the hand-computed degree values
    assert result == pytest.approx(np.deg2rad(expected_deg), rel=0, abs=2e-7)


def test_full_year_matches_sine_equation():
    days = np.arange(1, 367)
    # delta = 23.45 deg * sin(2*pi*(n + 284)/365), in radians
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi * (days + 284) / 365))
    result = declination_cooper69(days)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_array_shape_is_preserved():
    days = np.array([[1, 81], [172, 355]])
    result = declination_cooper69(days)
    assert np.shape(result) == (2, 2)


def test_fractional_day():
    # n=81.5: angle = 2*pi*365.5/365, equivalent to 2*pi*0.5/365
    # delta = 23.45 deg * sin(2*pi*0.5/365)
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi * 0.5 / 365))
    assert declination_cooper69(81.5) == pytest.approx(expected, rel=0, abs=1e-12)


def test_result_is_in_radians_and_bounded():
    result = declination_cooper69(np.arange(1, 367))
    # amplitude: 23.45 deg = 23.45*pi/180 = 0.409280 rad
    limit = np.deg2rad(23.45)
    assert np.all(np.abs(result) <= limit + 1e-12)
    assert np.max(result) > 0.409
    assert np.min(result) < -0.409


def test_period_is_365_days():
    days = np.arange(1, 100)
    # sin(x + 2*pi) = sin(x)
    np.testing.assert_allclose(declination_cooper69(days + 365),
                               declination_cooper69(days),
                               rtol=0, atol=1e-12)


def test_antisymmetric_about_day_81():
    offsets = np.arange(0, 81)
    # delta(81 + k) = 23.45*sin(2*pi*k/365) = -delta(81 - k)
    np.testing.assert_allclose(declination_cooper69(81 + offsets),
                               -declination_cooper69(81 - offsets),
                               rtol=0, atol=1e-12)


# LOOKS WRONG: the docstring equates 23.45 sin(2π(n+284)/365) with -23.45 cos(2π(n+10)/365), but I would expect an exact identity to need n+10.25 in the cosine (or to be labelled approximate), because the phases differ by 0.25 day, up to about 0.10 degrees; these tests follow the sine form.
