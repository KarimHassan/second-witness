# generated: astra / doc-only / irradiance.klucher
import numpy as np
import pytest

from pvlib.irradiance import klucher


@pytest.mark.parametrize(
    "tilt, expected",
    [
        (0, 200.0),    # 200 * (1 + 1) / 2 = 200
        (60, 150.0),   # 200 * (1 + 1/2) / 2 = 150
        (90, 100.0),   # 200 * (1 + 0) / 2 = 100
        (120, 50.0),   # 200 * (1 - 1/2) / 2 = 50
        (180, 0.0),    # 200 * (1 - 1) / 2 = 0
    ],
)
def test_overcast_sky(tilt, expected):
    # F' = 1 - (200/200)^2 = 0, so both correction factors equal 1.
    result = klucher(tilt, 180, 200, 200, 45, 150)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_zero_diffuse_irradiance():
    # F' = 1 - (0/800)^2 = 1, and DHI multiplies the entire expression.
    expected = 0.0  # 0 * (3/4) * (1 + 1/8) * (1 + 3*sqrt(3)/8) = 0
    result = klucher(60, 180, 0, 800, 60, 180)
    assert result == pytest.approx(expected, abs=1e-12)


def test_horizontal_surface_sun_at_zenith():
    # beta = 0 and theta_z = 0, so both sine terms vanish.
    expected = 120.0  # 120 * (1 + 1)/2 * 1 * 1 = 120
    result = klucher(0, 180, 120, 600, 0, 90)
    assert result == pytest.approx(expected, rel=1e-12)


def test_horizontal_surface_oblique_sun():
    # F' = 1 - (100/200)^2 = 3/4.
    # cos(theta) = cos(30 degrees) = sqrt(3)/2.
    expected = 107.03125  # 100 * 1 * 1 * (1 + (3/4)*(3/4)*(1/8))
    result = klucher(0, 180, 100, 200, 30, 120)
    assert result == pytest.approx(expected, rel=1e-12)


def test_tilted_surface_sun_at_zenith():
    # F' = 1 - (100/200)^2 = 3/4.
    # sin(beta/2)^3 = sin(30 degrees)^3 = 1/8.
    expected = 82.03125  # 100 * (3/4) * (1 + (3/4)*(1/8)) * 1
    result = klucher(60, 180, 100, 200, 0, 180)
    assert result == pytest.approx(expected, rel=1e-12)


def test_sun_normal_to_tilted_surface():
    # beta = theta_z = 60 degrees and azimuths coincide, so cos(theta) = 1.
    # F' = 1 - (100/200)^2 = 3/4.
    expected = (
        100 * (3 / 4) * (35 / 32) * (1 + 9 * np.sqrt(3) / 32)
    )  # 100 * (3/4) * (1 + (3/4)*(1/8)) * (1 + (3/4)*1*(sqrt(3)/2)^3)
    result = klucher(60, 180, 100, 200, 60, 180)
    assert result == pytest.approx(expected, rel=1e-12)


def test_grazing_incidence():
    # Opposite azimuths give cos(theta) = cos(60 + 30 degrees) = 0.
    # F' = 1 - (100/200)^2 = 3/4.
    expected = 82.03125  # 100 * (3/4) * (1 + (3/4)*(1/8)) * (1 + 0)
    result = klucher(60, 180, 100, 200, 30, 0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_oblique_incidence_with_azimuth_difference():
    # F' = 1 - (120/360)^2 = 8/9.
    # cos(theta) = cos(60)*cos(30) + sin(60)*sin(30)*cos(60)
    #            = sqrt(3)/4 + sqrt(3)/8 = 3*sqrt(3)/8.
    expected = (
        120 * (3 / 4) * (10 / 9) * (1 + 3 / 64)
    )  # 120 * (3/4) * (1 + (8/9)*(1/8)) * (1 + (8/9)*(27/64)*(1/8))
    result = klucher(60, 150, 120, 360, 30, 90)
    assert result == pytest.approx(expected, rel=1e-12)


def test_vertical_surface_sun_at_horizon():
    # F' = 1 - (100/200)^2 = 3/4.
    # cos(theta) = 1, sin(theta_z) = 1, sin(beta/2)^3 = sqrt(2)/4.
    expected = (
        100 * (1 / 2) * (1 + 3 * np.sqrt(2) / 16) * (7 / 4)
    )  # 100 * (1/2) * (1 + (3/4)*(sqrt(2)/4)) * (1 + (3/4)*1*1)
    result = klucher(90, 180, 100, 200, 90, 180)
    assert result == pytest.approx(expected, rel=1e-12)


def test_sun_behind_surface_squared_incidence_cosine():
    # Opposite azimuths give cos(theta) = cos(60 + 60 degrees) = -1/2.
    # The documented equation uses cos(theta)^2 = (-1/2)^2 = 1/4.
    # F' = 1 - (100/200)^2 = 3/4.
    expected = (
        100 * (3 / 4) * (35 / 32) * (1 + 9 * np.sqrt(3) / 128)
    )  # 100 * (3/4) * (1 + (3/4)*(1/8)) * (1 + (3/4)*(1/4)*(sqrt(3)/2)^3)
    result = klucher(60, 180, 100, 200, 60, 0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_array_inputs_with_different_sky_conditions():
    dhi = np.array([0.0, 100.0, 200.0, 150.0])
    ghi = np.array([400.0, 200.0, 200.0, 600.0])
    # beta = 60 degrees, theta_z = 0, so the incidence correction is 1.
    expected = np.array([
        0.0,           # 0 * (3/4) * (1 + 1*(1/8)) = 0
        82.03125,      # 100 * (3/4) * (1 + (3/4)*(1/8))
        150.0,         # 200 * (3/4) * (1 + 0*(1/8))
        125.68359375,  # 150 * (3/4) * (1 + (15/16)*(1/8))
    ])
    result = klucher(60, 180, dhi, ghi, 0, 180)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_array_solar_azimuths():
    solar_azimuth = np.array([90.0, 120.0, 180.0, 240.0, 270.0])
    # beta = 90 degrees and theta_z = 30 degrees.
    # cos(theta) = (1/2)*cos(surface_azimuth - solar_azimuth).
    # F' = 1 - (100/200)^2 = 3/4.
    base = 50 * (1 + 3 * np.sqrt(2) / 16)  # 100*(1/2)*(1 + (3/4)*(sqrt(2)/4))
    expected = np.array([
        base,                  # base * (1 + (3/4)*0*(1/8))
        base * (1 + 3 / 512),  # base * (1 + (3/4)*(1/16)*(1/8))
        base * (1 + 3 / 128),  # base * (1 + (3/4)*(1/4)*(1/8))
        base * (1 + 3 / 512),  # base * (1 + (3/4)*(1/16)*(1/8))
        base,                  # base * (1 + (3/4)*0*(1/8))
    ])
    result = klucher(90, 180, 100, 200, 30, solar_azimuth)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
