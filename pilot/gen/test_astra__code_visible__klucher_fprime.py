# generated: astra / code-visible / klucher-fprime
import numpy as np
import pytest

from pvlib.irradiance import klucher


@pytest.mark.parametrize(
    "surface_tilt,surface_azimuth,dhi,ghi,solar_zenith,solar_azimuth",
    [
        (0, 180, 100, 500, 30, 180),
        (30, 180, 150, 600, 45, 180),
        (45, 135, 200, 800, 60, 210),
        (60, 180, 300, 600, 60, 180),
        (90, 90, 120, 750, 75, 90),
        (25, 270, 80, 900, 40, 250),
        (70, 180, 250, 500, 65, 0),
        (120, 225, 175, 700, 55, 225),
    ],
)
def test_klucher_documented_equation(
    surface_tilt, surface_azimuth, dhi, ghi, solar_zenith, solar_azimuth
):
    beta = np.deg2rad(surface_tilt)
    zenith = np.deg2rad(solar_zenith)
    azimuth_difference = np.deg2rad(solar_azimuth - surface_azimuth)

    cos_incidence = max(
        0.0,
        np.cos(beta) * np.cos(zenith)
        + np.sin(beta) * np.sin(zenith) * np.cos(azimuth_difference),
    )
    modulation = 1 - (dhi / ghi) ** 2
    expected = (
        dhi
        * (1 + np.cos(beta)) / 2
        * (1 + modulation * np.sin(beta / 2) ** 3)
        * (1 + modulation * cos_incidence ** 2 * np.sin(zenith) ** 3)
    )

    actual = klucher(
        surface_tilt, surface_azimuth, dhi, ghi, solar_zenith, solar_azimuth
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "tilt,expected",
    [
        (0, 400.0),
        (60, 300.0),
        (90, 200.0),
        (120, 100.0),
        (180, 0.0),
    ],
)
def test_klucher_overcast_isotropic_limit(tilt, expected):
    actual = klucher(tilt, 135, 400, 400, 50, 210)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_klucher_horizontal_surface():
    # At 30 degrees zenith, cos(theta)^2 sin(zenith)^3 = 3/32.
    expected = 200 * (1 + (3 / 4) * (3 / 32))
    actual = klucher(0, 180, 200, 400, 30, 90)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_klucher_sun_at_zenith():
    # The circumsolar factor is unity and sin(tilt / 2)^3 = 1/8.
    expected = 200 * (3 / 4) * (1 + (3 / 4) / 8)
    actual = klucher(60, 180, 200, 400, 0, 45)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_klucher_normal_incidence():
    # Matching tilt, zenith, and azimuth gives cos(theta) = 1.
    expected = (
        200
        * (3 / 4)
        * (1 + (3 / 4) / 8)
        * (1 + (3 / 4) * 3 * np.sqrt(3) / 8)
    )
    actual = klucher(60, 180, 200, 400, 60, 180)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_klucher_sun_behind_surface():
    # Negative incidence projection must be clipped before squaring.
    expected = 200 * (3 / 4) * (1 + (3 / 4) / 8)
    actual = klucher(60, 180, 200, 400, 60, 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_klucher_oblique_incidence():
    # Tilt 60, zenith 30, and azimuth difference 60 give cos(theta)^2 = 27/64.
    expected = (
        200
        * (3 / 4)
        * (1 + (3 / 4) / 8)
        * (1 + (3 / 4) * (27 / 64) / 8)
    )
    actual = klucher(60, 120, 200, 400, 30, 180)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("ghi", [0.0, 100.0, 1000.0])
def test_klucher_zero_diffuse_irradiance(ghi):
    actual = klucher(35, 180, 0.0, ghi, 50, 160)
    np.testing.assert_allclose(actual, 0.0, rtol=0, atol=0)


def test_klucher_vectorized_modulation():
    dhi = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
    ghi = np.full(5, 400.0)
    modulation = np.array([1.0, 15 / 16, 3 / 4, 7 / 16, 0.0])

    expected = dhi * (3 / 4) * (1 + modulation / 8)
    actual = klucher(60, 180, dhi, ghi, 0, 180)

    np.testing.assert_equal(np.shape(actual), expected.shape)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_klucher_vectorized_day_and_night():
    dhi = np.array([0.0, 200.0, 400.0, 0.0])
    ghi = np.array([0.0, 400.0, 400.0, 0.0])
    zenith = np.array([110.0, 30.0, 45.0, 105.0])

    expected = np.array([0.0, 200 * (1 + (3 / 4) * (3 / 32)), 400.0, 0.0])
    actual = klucher(0, 180, dhi, ghi, zenith, 180)

    np.testing.assert_equal(np.shape(actual), expected.shape)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_klucher_broadcasting_surface_and_solar_angles():
    tilt = np.array([[0.0], [60.0], [90.0]])
    solar_azimuth = np.array([0.0, 90.0, 180.0])
    modulation = 3 / 4
    sin_zenith_cubed = 3 * np.sqrt(3) / 8

    sky_fraction = np.array([[1.0], [3 / 4], [1 / 2]])
    sin_half_tilt_cubed = np.array([[0.0], [1 / 8], [np.sqrt(2) / 4]])
    clipped_cos_incidence_squared = np.array(
        [
            [1 / 4, 1 / 4, 1 / 4],
            [0.0, 1 / 16, 1.0],
            [0.0, 0.0, 3 / 4],
        ]
    )
    expected = (
        200
        * sky_fraction
        * (1 + modulation * sin_half_tilt_cubed)
        * (1 + modulation * clipped_cos_incidence_squared * sin_zenith_cubed)
    )

    actual = klucher(tilt, 180, 200, 400, 60, solar_azimuth)

    np.testing.assert_equal(np.shape(actual), (3, 3))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
