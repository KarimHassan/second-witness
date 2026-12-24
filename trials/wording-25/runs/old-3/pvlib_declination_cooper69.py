import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69

# 23.45 deg in radians: 23.45 * pi / 180 = 0.40927970959267024
MAX_DEC = 0.40927970959267024
ATOL = 1e-12


def expected_sine_form(n):
    # delta_deg = 23.45 * sin(2*pi/365 * (n + 284)); the result is in radians
    return np.deg2rad(23.45 * np.sin(2 * np.pi / 365 * (n + 284)))


def test_zero_crossing_spring():
    # n = 81: 81 + 284 = 365, sin(2*pi) = 0
    assert declination_cooper69(81) == pytest.approx(0.0, abs=ATOL)


def test_zero_crossing_autumn():
    # n = 263.5: 263.5 + 284 = 547.5 = 1.5 * 365, sin(3*pi) = 0
    assert declination_cooper69(263.5) == pytest.approx(0.0, abs=ATOL)


def test_maximum_is_returned_in_radians():
    # n = 172.25: 456.25 = 1.25 * 365, sin(5*pi/2) = 1, so +23.45 deg
    assert declination_cooper69(172.25) == pytest.approx(MAX_DEC, abs=ATOL)


def test_minimum():
    # n = 354.75: 638.75 = 1.75 * 365, sin(7*pi/2) = -1, so -23.45 deg
    assert declination_cooper69(354.75) == pytest.approx(-MAX_DEC, abs=ATOL)


@pytest.mark.parametrize("n, phase", [
    (1, 285),    # 1 + 284 = 285
    (45, 329),   # 45 + 284 = 329
    (100, 384),  # 100 + 284 = 384
    (172, 456),  # 172 + 284 = 456
    (200, 484),  # 200 + 284 = 484
    (355, 639),  # 355 + 284 = 639
    (365, 649),  # 365 + 284 = 649
    (366, 650),  # 366 + 284 = 650
])
def test_integer_days_follow_sine_form(n, phase):
    # 23.45 * sin(2*pi * phase / 365) degrees, converted to radians
    expected = MAX_DEC * np.sin(2 * np.pi * phase / 365)
    assert declination_cooper69(n) == pytest.approx(expected, abs=ATOL)


@pytest.mark.parametrize("n, sign", [
    (1, -1),    # phase 285/365 = 0.781 cycle, sine is negative
    (172, 1),   # phase 456/365 = 1.249 cycle, sine is positive
    (355, -1),  # phase 639/365 = 1.751 cycle, sine is negative
])
def test_season_sign(n, sign):
    assert np.sign(declination_cooper69(n)) == sign


def test_array_input():
    n = np.array([1, 81, 172, 263, 355])
    result = declination_cooper69(n)
    assert np.shape(result) == n.shape
    # elementwise sine form: phases are 285, 365, 456, 547, 639
    np.testing.assert_allclose(result, expected_sine_form(n),
                               rtol=0, atol=ATOL)


def test_full_year_values_and_bounds():
    n = np.arange(1, 366)
    result = declination_cooper69(n)
    np.testing.assert_allclose(result, expected_sine_form(n),
                               rtol=0, atol=ATOL)
    # amplitude is 23.45 deg = 0.40927970959267024 rad
    assert np.all(np.abs(result) <= MAX_DEC + ATOL)


def test_period_is_365_days():
    # (n + 365 + 284) differs from (n + 284) by exactly one cycle
    n = np.array([1.0, 50.0, 200.0])
    np.testing.assert_allclose(declination_cooper69(n + 365),
                               declination_cooper69(n),
                               rtol=0, atol=ATOL)


# LOOKS WRONG: the sine form (n + 284) is stated as equal to -23.45*cos(2*pi/365*(n + 10)), but I would expect "approximately equal" or an offset of 10.25, because the cosine form equals a sine with n + 283.75 and differs by up to about 0.1 deg.
# LOOKS WRONG: the equation gives delta with amplitude 23.45, which is in degrees, while the return value is stated to be radians; I would expect the equation to include the factor pi/180.
