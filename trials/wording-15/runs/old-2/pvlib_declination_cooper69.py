import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69

# Expected values use delta_deg = 23.45 * sin(2*pi/365 * (n + 284)),
# converted to radians (pi/180).
MAX_RAD = 0.40927970959267  # 23.45 * 0.017453292519943295


def test_zero_crossing_march():
    # n=81: 81 + 284 = 365, sin(2*pi) = 0
    assert declination_cooper69(81) == pytest.approx(0.0, abs=1e-12)


def test_zero_crossing_september():
    # n=263.5: 263.5 + 284 = 547.5 = 1.5 * 365, sin(3*pi) = 0
    assert declination_cooper69(263.5) == pytest.approx(0.0, abs=1e-12)


def test_maximum_is_positive_23_45_degrees_in_radians():
    # n=172.25: 456.25 = 1.25 * 365, sin = 1, so 23.45 deg = MAX_RAD
    assert declination_cooper69(172.25) == pytest.approx(MAX_RAD, abs=1e-12)


def test_minimum_is_negative_23_45_degrees_in_radians():
    # n=354.75: 638.75 = 1.75 * 365, sin = -1, so -23.45 deg = -MAX_RAD
    assert declination_cooper69(354.75) == pytest.approx(-MAX_RAD, abs=1e-12)


def test_january_first():
    # n=1: sin(2*pi*285/365) = -cos(11.0959 deg) = -0.981306
    # 23.45 * -0.981306 = -23.0116 deg
    expected = -23.0116 * np.pi / 180
    assert declination_cooper69(1) == pytest.approx(expected, abs=2e-6)


def test_day_after_march_zero():
    # n=82: sin(2*pi/365) = 0.0172134; 23.45 * 0.0172134 = 0.403654 deg
    expected = 0.403654 * np.pi / 180
    assert declination_cooper69(82) == pytest.approx(expected, abs=1e-7)


def test_day_before_march_zero():
    # n=80: sin(-2*pi/365) = -0.0172134, giving -0.403654 deg
    expected = -0.403654 * np.pi / 180
    assert declination_cooper69(80) == pytest.approx(expected, abs=1e-7)


def test_june_solstice_day():
    # n=172: 0.25 day before the peak; cos(2*pi*0.25/365) = 0.99999074
    # 23.45 * 0.99999074 = 23.449783 deg
    expected = 23.449783 * np.pi / 180
    assert declination_cooper69(172) == pytest.approx(expected, abs=1e-7)


def test_december_solstice_day():
    # n=355: 0.25 day after the trough, giving -23.449783 deg
    expected = -23.449783 * np.pi / 180
    assert declination_cooper69(355) == pytest.approx(expected, abs=1e-7)


def test_period_is_365_days():
    # (n + 365 + 284) adds exactly 2*pi to the argument
    days = np.array([1, 50, 100, 200, 300])
    np.testing.assert_allclose(declination_cooper69(days + 365),
                               declination_cooper69(days), rtol=0, atol=1e-12)


def test_array_input():
    days = np.array([81.0, 172.25, 263.5, 354.75])
    # sin of 2*pi, 2.5*pi, 3*pi, 3.5*pi = 0, 1, 0, -1
    expected = np.array([0.0, MAX_RAD, 0.0, -MAX_RAD])
    result = declination_cooper69(days)
    assert result.shape == days.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_full_year_matches_sine_equation():
    days = np.arange(1, 367)
    # documented sine form, degrees converted to radians
    expected = 23.45 * np.sin(2 * np.pi * (days + 284) / 365) * np.pi / 180
    np.testing.assert_allclose(declination_cooper69(days), expected,
                               rtol=0, atol=1e-12)


def test_full_year_within_bounds():
    # |sin| <= 1, so |delta| <= 23.45 deg = MAX_RAD
    result = declination_cooper69(np.arange(1, 367))
    assert np.all(np.abs(result) <= MAX_RAD + 1e-12)


# LOOKS WRONG: the docstring states 23.45 sin(2π(n+284)/365) equals -23.45 cos(2π(n+10)/365), but the cosine form equals a sine with offset 283.75, not 284, so the two differ by a quarter day (up to about 0.1 degree); they should be described as approximations, and these tests use the sine form.
