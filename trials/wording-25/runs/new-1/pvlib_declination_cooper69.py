import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69


def expected_rad(degrees):
    return np.deg2rad(degrees)


@pytest.mark.parametrize(
    "day, degrees",
    [
        # 23.45*sin(2*pi*(1+284)/365) = -23.45*sin(2*pi*80/365) = -23.0116 deg
        (1, -23.45 * np.sin(2 * np.pi * 80 / 365)),
        # 23.45*sin(2*pi*(172+284)/365) = 23.45*sin(2*pi*91/365) = 23.4498 deg
        (172, 23.45 * np.sin(2 * np.pi * 91 / 365)),
        # 23.45*sin(2*pi*(264+284)/365) = 23.45*sin(2*pi*183/365) = -0.2018 deg
        (264, 23.45 * np.sin(2 * np.pi * 183 / 365)),
        # 23.45*sin(2*pi*(355+284)/365) = 23.45*sin(2*pi*274/365) = -23.4498 deg
        (355, 23.45 * np.sin(2 * np.pi * 274 / 365)),
        # 23.45*sin(2*pi*(365+284)/365) = 23.45*sin(2*pi*284/365) = -23.0859 deg
        (365, 23.45 * np.sin(2 * np.pi * 284 / 365)),
    ],
)
def test_matches_sine_equation(day, degrees):
    assert declination_cooper69(day) == pytest.approx(
        expected_rad(degrees), abs=1e-10
    )


def test_zero_crossing_on_day_81():
    # 81 + 284 = 365, so 23.45*sin(2*pi) = 0
    assert declination_cooper69(81) == pytest.approx(0.0, abs=1e-10)


def test_positive_peak():
    # 172.25 + 284 = 456.25 = 1.25*365, so 23.45*sin(pi/2) = 23.45 deg
    assert declination_cooper69(172.25) == pytest.approx(
        expected_rad(23.45), abs=1e-10
    )


def test_negative_peak():
    # 354.75 + 284 = 638.75 = 1.75*365, so 23.45*sin(3*pi/2) = -23.45 deg
    assert declination_cooper69(354.75) == pytest.approx(
        expected_rad(-23.45), abs=1e-10
    )


def test_array_input():
    days = np.array([1, 81, 172, 355])
    # offsets (n + 284) mod 365 are 285, 0, 91, 274
    offsets = np.array([285, 0, 91, 274])
    expected = np.deg2rad(23.45 * np.sin(2 * np.pi * offsets / 365))
    result = declination_cooper69(days)
    assert np.shape(result) == days.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-10)


def test_period_is_365_days():
    days = np.arange(1, 366)
    # sin(2*pi*(n + 365 + 284)/365) = sin(2*pi*(n + 284)/365 + 2*pi)
    np.testing.assert_allclose(
        declination_cooper69(days + 365),
        declination_cooper69(days),
        rtol=0,
        atol=1e-10,
    )


def test_full_year_stays_within_bounds_in_radians():
    days = np.arange(1, 367)
    # |23.45*sin(x)| <= 23.45 deg = 0.40928 rad
    result = declination_cooper69(days)
    assert np.all(np.abs(result) <= np.deg2rad(23.45) + 1e-12)


# LOOKS WRONG: the sine form (n+284) is stated to equal the cosine form -cos(2*pi*(n+10)/365), but I would expect an offset of n+283.75 for equality (or n+9.75 in the cosine), since they differ by 0.25 day, up to about 0.1 degree.
# LOOKS WRONG: the equation sets delta = 23.45*sin(...), which is in degrees, while the function is documented to return radians; the equation should include the factor pi/180.
