# generated: astra / informed / klucher-fprime
import numpy as np
import pytest

from pvlib.irradiance import klucher


def test_overcast_tilted_surface():
    # F' = 1 - (200/200)^2 = 0; Id = 200 * (1 + 1/2)/2 = 150.
    expected = 150.0
    actual = klucher(60, 180, 200, 200, 45, 180)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_overcast_vertical_surface():
    # F' = 1 - (300/300)^2 = 0; Id = 300 * (1 + 0)/2 = 150.
    expected = 150.0
    actual = klucher(90, 90, 300, 300, 60, 120)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_horizontal_surface_sun_at_zenith():
    # F' = 1 - (100/400)^2 = 15/16; Id = 100 * 1 * 1 * 1 = 100.
    expected = 100.0
    actual = klucher(0, 180, 100, 400, 0, 180)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_horizontal_surface_oblique_sun():
    # F' = 1 - (128/256)^2 = 3/4; cos^2(theta) = cos^2(30 degrees) = 3/4.
    # Id = 128 * 1 * 1 * (1 + (3/4)*(3/4)*(1/2)^3) = 137.
    expected = 137.0
    actual = klucher(0, 180, 128, 256, 30, 90)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_tilted_surface_sun_at_zenith():
    # F' = 1 - (120/360)^2 = 8/9; sin^3(zenith) = 0.
    # Id = 120 * (3/4) * (1 + (8/9)*(1/2)^3) * 1 = 100.
    expected = 100.0
    actual = klucher(60, 180, 120, 360, 0, 180)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_sun_normal_to_tilted_surface():
    # F' = 1 - (128/256)^2 = 3/4; theta = 0 degrees.
    # Id = 128 * (3/4) * (1 + (3/4)/8) * (1 + (3/4)*3*sqrt(3)/8).
    expected = 105.0 * (1.0 + 9.0 * np.sqrt(3.0) / 32.0)
    actual = klucher(60, 180, 128, 256, 60, 180)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_perpendicular_azimuths():
    # F' = 1 - (128/256)^2 = 3/4.
    # cos(theta) = cos(60)*cos(60) + sin(60)*sin(60)*cos(90) = 1/4.
    # Id = 128 * (3/4) * (1 + (3/4)/8) * (1 + (3/4)*(1/16)*3*sqrt(3)/8).
    expected = 105.0 * (1.0 + 9.0 * np.sqrt(3.0) / 512.0)
    actual = klucher(60, 180, 128, 256, 60, 90)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_grazing_incidence():
    # F' = 1 - (128/256)^2 = 3/4; theta = 60 + 30 = 90 degrees.
    # Id = 128 * (3/4) * (1 + (3/4)*(1/2)^3) * 1 = 105.
    expected = 105.0
    actual = klucher(60, 180, 128, 256, 30, 0)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_vertical_surface_sun_at_horizon():
    # F' = 1 - (80/400)^2 = 24/25; theta = 0 degrees.
    # Id = 80 * (1/2) * (1 + (24/25)*sqrt(2)/4) * (1 + 24/25).
    expected = 40.0 * (1.0 + 6.0 * np.sqrt(2.0) / 25.0) * (49.0 / 25.0)
    actual = klucher(90, 270, 80, 400, 90, 270)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_zero_diffuse_irradiance():
    # F' = 1 - (0/800)^2 = 1; Id = 0 times finite geometric factors = 0.
    expected = 0.0
    actual = klucher(35, 180, 0, 800, 50, 150)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_downward_facing_surface():
    # F' = 1 - (100/500)^2 = 24/25; (1 + cos(180))/2 = 0, so Id = 0.
    expected = 0.0
    actual = klucher(180, 180, 100, 500, 45, 180)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_vectorized_diffuse_fractions():
    dhi = np.array([0.0, 64.0, 128.0, 192.0, 256.0])
    ghi = np.full(5, 256.0)
    # Tilt = 60 degrees and zenith = 0 give Id = DHI * (3/4) * (1 + F'/8).
    expected = np.array([
        0.0,       # 0 * (3/4) * (1 + (1 - 0^2)/8).
        53.625,    # 64 * (3/4) * (1 + (1 - (1/4)^2)/8).
        105.0,     # 128 * (3/4) * (1 + (1 - (1/2)^2)/8).
        151.875,   # 192 * (3/4) * (1 + (1 - (3/4)^2)/8).
        192.0,     # 256 * (3/4) * (1 + (1 - 1^2)/8).
    ])
    actual = klucher(60, 180, dhi, ghi, 0, 180)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_vectorized_surface_orientations():
    surface_tilt = np.array([0.0, 60.0, 60.0, 90.0])
    surface_azimuth = np.array([180.0, 180.0, 90.0, 180.0])
    # F' = 1 - (128/256)^2 = 3/4; sin^3(60 degrees) = 3*sqrt(3)/8.
    expected = np.array([
        # cos(theta) = 1/2; Id = 128 * (1 + (3/4)*(1/4)*3*sqrt(3)/8).
        128.0 * (1.0 + 9.0 * np.sqrt(3.0) / 128.0),
        # cos(theta) = 1; Id = 128 * (3/4) * (35/32) * (1 + 9*sqrt(3)/32).
        105.0 * (1.0 + 9.0 * np.sqrt(3.0) / 32.0),
        # cos(theta) = 1/4; Id = 128 * (3/4) * (35/32) * (1 + 9*sqrt(3)/512).
        105.0 * (1.0 + 9.0 * np.sqrt(3.0) / 512.0),
        # cos(theta) = sqrt(3)/2; Id = 128 * (1/2) * (1 + (3/4)*sqrt(2)/4)
        # * (1 + (3/4)*(3/4)*3*sqrt(3)/8).
        64.0 * (1.0 + 3.0 * np.sqrt(2.0) / 16.0)
        * (1.0 + 27.0 * np.sqrt(3.0) / 128.0),
    ])
    actual = klucher(surface_tilt, surface_azimuth, 128, 256, 60, 180)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
