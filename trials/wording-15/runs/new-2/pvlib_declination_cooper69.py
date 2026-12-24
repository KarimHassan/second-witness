import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69

# Expected values use the sine form, as attributed to Cooper:
# delta[rad] = 23.45 * pi/180 * sin(2*pi/365 * (n + 284))
# Amplitude: 23.45 * 0.01745329252 = 0.409279709 rad
AMPLITUDE = 0.409279709


@pytest.mark.parametrize(
    "dayofyear, expected",
    [
        # sin(2*pi*285/365) = -sin(2*pi*80/365) = -0.981306471
        # 0.409279709 * -0.981306471 = -0.401628827
        (1, -0.401628827),
        # 81 + 284 = 365, sin(2*pi) = 0
        (81, 0.0),
        # 172 + 284 - 365 = 91, sin(2*pi*91/365) = 0.999990740
        # 0.409279709 * 0.999990740 = 0.409275919
        (172, 0.409275919),
        # 264 + 284 - 365 = 183, sin(2*pi*183/365) = -0.008606997
        # 0.409279709 * -0.008606997 = -0.003522669
        (264, -0.003522669),
        # 355 + 284 - 365 = 274, sin(2*pi*274/365) = -0.999990740
        # 0.409279709 * -0.999990740 = -0.409275919
        (355, -0.409275919),
        # 365 + 284 - 365 = 284, sin(2*pi*284/365) = -0.984473817
        # 0.409279709 * -0.984473817 = -0.402925158
        (365, -0.402925158),
    ],
)
def test_known_days(dayofyear, expected):
    assert declination_cooper69(dayofyear) == pytest.approx(expected, abs=1e-8)


def test_full_year_matches_sine_equation():
    days = np.arange(1, 366)
    # documented sine form, converted from degrees to radians
    expected = np.deg2rad(23.45) * np.sin(2 * np.pi / 365 * (days + 284))
    result = declination_cooper69(days)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_array_shape_is_preserved():
    days = np.array([[1, 81], [172, 355]])
    result = declination_cooper69(days)
    assert np.shape(result) == (2, 2)
    # values as derived in test_known_days
    expected = np.array([[-0.401628827, 0.0], [0.409275919, -0.409275919]])
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-8)


def test_return_units_are_radians():
    result = declination_cooper69(np.arange(1, 366))
    # the amplitude is 0.409279709 rad, not 23.45
    assert np.max(np.abs(result)) <= AMPLITUDE + 1e-9
    assert np.max(result) == pytest.approx(AMPLITUDE, abs=1e-4)
    assert np.min(result) == pytest.approx(-AMPLITUDE, abs=1e-4)


def test_period_is_365_days():
    days = np.arange(1, 366)
    # sin has period 2*pi, so n and n + 365 give the same value
    np.testing.assert_allclose(
        declination_cooper69(days + 365),
        declination_cooper69(days),
        rtol=0,
        atol=1e-12,
    )


# LOOKS WRONG: the docstring states 23.45 sin(2*pi/365 (n+284)) = -23.45 cos(2*pi/365 (n+10)), but these are not equal; the cosine form equals a sine with n+283.75 (a shift of 365/4 = 91.25 days), so the two differ by up to about 0.1 degrees and should be described as approximations of each other or made consistent.
