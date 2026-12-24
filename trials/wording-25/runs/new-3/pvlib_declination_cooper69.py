import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69


# delta = 23.45 deg * sin(2*pi/365 * (n + 284)), returned in radians.
# 2*pi/365 = 0.01721420632 rad/day
# 23.45 deg = 23.45 * pi/180 = 0.4092797096 rad
AMPLITUDE = 0.4092797096
ATOL = 1e-8


@pytest.mark.parametrize(
    "day, expected_deg",
    [
        # n+284 = 285 = 365-80; -sin(80*0.01721420632 = 1.377136506)
        # = -0.981306471; *23.45 = -23.01163674
        (1, -23.01163674),
        # n+284 = 456 = 365+91; sin(91*0.01721420632 = 1.566492775)
        # = 0.999990740; *23.45 = 23.44978285
        (172, 23.44978285),
        # n+284 = 548 = 365+183; sin(183*0.01721420632 = 3.150199757)
        # = -0.008606997; *23.45 = -0.20183408
        (264, -0.20183408),
        # n+284 = 639 = 365+274; sin(274*0.01721420632 = 4.716692532)
        # = -0.999990740; *23.45 = -23.44978285
        (355, -23.44978285),
    ],
)
def test_values_from_sine_equation(day, expected_deg):
    # radians = degrees * pi/180
    expected = expected_deg * np.pi / 180
    assert declination_cooper69(day) == pytest.approx(expected, abs=ATOL)


def test_zero_at_day_81():
    # n+284 = 365; sin(2*pi) = 0
    assert declination_cooper69(81) == pytest.approx(0.0, abs=ATOL)


def test_zero_half_period_after_day_81():
    # n = 81 + 365/2 = 263.5; n+284 = 547.5 = 1.5*365; sin(3*pi) = 0
    assert declination_cooper69(263.5) == pytest.approx(0.0, abs=ATOL)


def test_maximum_is_positive_amplitude_in_radians():
    # n+284 = 456.25 = 1.25*365; sin(2.5*pi) = 1; +0.4092797096 rad
    assert declination_cooper69(172.25) == pytest.approx(AMPLITUDE, abs=ATOL)


def test_minimum_is_negative_amplitude_in_radians():
    # n+284 = 638.75 = 1.75*365; sin(3.5*pi) = -1; -0.4092797096 rad
    assert declination_cooper69(354.75) == pytest.approx(-AMPLITUDE, abs=ATOL)


def test_period_is_365_days():
    days = np.array([1.0, 50.0, 172.0, 300.0])
    # sin(2*pi/365 * (n+365+284)) = sin(2*pi/365 * (n+284) + 2*pi)
    np.testing.assert_allclose(
        declination_cooper69(days + 365),
        declination_cooper69(days),
        rtol=0,
        atol=ATOL,
    )


def test_array_input():
    days = np.array([81.0, 172.25, 263.5, 354.75])
    # sin(2*pi), sin(2.5*pi), sin(3*pi), sin(3.5*pi) = 0, 1, 0, -1
    expected = np.array([0.0, AMPLITUDE, 0.0, -AMPLITUDE])
    result = declination_cooper69(days)
    assert np.shape(result) == days.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=ATOL)


def test_full_year_stays_within_amplitude():
    days = np.arange(1, 366)
    # |sin| <= 1, so |delta| <= 0.4092797096 rad
    result = declination_cooper69(days)
    assert np.all(np.abs(result) <= AMPLITUDE + ATOL)


# LOOKS WRONG: the docstring equates 23.45 sin(2*pi/365*(n+284)) with -23.45 cos(2*pi/365*(n+10)), but these are not identical; the cosine form matching the sine needs (n+10) replaced by (n+9.75), since a quarter period is 91.25 days, and as written they differ by up to about 0.1 degrees.

# WORDING: the summary attributes the equation to Cooper (1969), but the reference list has no Cooper entry; add the Cooper (1969) citation.
