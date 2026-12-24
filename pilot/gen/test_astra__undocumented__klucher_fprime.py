# generated: astra / undocumented / klucher-fprime
import numpy as np
import pytest

from pvlib.irradiance import klucher


@pytest.mark.parametrize(
    "surface_tilt, expected",
    [
        (0, 200.0),
        (30, 100.0 * (1 + np.sqrt(3) / 2)),
        (60, 150.0),
        (90, 100.0),
        (180, 0.0),
    ],
)
def test_overcast_isotropic_diffuse(surface_tilt, expected):
    result = klucher(surface_tilt, 180, 200.0, 200.0, 45, 180)
    assert result == pytest.approx(expected, abs=1e-12)


def test_horizontal_surface_sun_at_zenith():
    result = klucher(0, 180, 120.0, 800.0, 0, 180)
    assert result == pytest.approx(120.0)


def test_horizontal_surface_oblique_sun():
    # Klucher's clearness factor is 1 - (DHI / GHI)**2.
    # At 45 degrees, cos(theta)**2 * sin(zenith)**3 = sqrt(2)/8.
    expected = 100.0 * (1 + 0.75 * np.sqrt(2) / 8)
    result = klucher(0, 180, 100.0, 200.0, 45, 180)
    assert result == pytest.approx(expected, rel=1e-12)


def test_surface_normal_aligned_with_sun():
    # Tilt and zenith are 60 degrees, so the incidence angle is zero.
    # The three geometric factors use 3/4, sin(30)**3, and sin(60)**3.
    expected = 150.0 * (1 + 3 / 32) * (1 + 9 * np.sqrt(3) / 32)
    result = klucher(60, 180, 200.0, 400.0, 60, 180)
    assert result == pytest.approx(expected, rel=1e-12)


def test_vertical_surface_sun_at_zenith():
    # Only the horizon-brightening correction contributes.
    expected = 50.0 * (1 + 15 * np.sqrt(2) / 64)
    result = klucher(90, 180, 100.0, 400.0, 0, 180)
    assert result == pytest.approx(expected, rel=1e-12)


def test_vertical_surface_oblique_incidence():
    # The incidence projection is sin(30) * cos(60) = 1/4.
    expected = 50.0 * (1 + 15 * np.sqrt(2) / 64) * (1 + 15 / 2048)
    result = klucher(90, 180, 100.0, 400.0, 30, 120)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("solar_azimuth", [0, 30, 330])
def test_sun_behind_surface_has_no_circumsolar_enhancement(solar_azimuth):
    # A negative incidence projection must be clipped before squaring.
    expected = 100.0 * (1 + 3 * np.sqrt(2) / 16)
    result = klucher(90, 180, 200.0, 400.0, 60, solar_azimuth)
    assert result == pytest.approx(expected, rel=1e-12)


def test_zero_irradiance_scalar():
    result = klucher(45, 180, 0.0, 0.0, 90, 270)
    assert result == pytest.approx(0.0)


def test_zero_diffuse_with_positive_global_irradiance():
    result = klucher(60, 180, 0.0, 800.0, 60, 180)
    assert result == pytest.approx(0.0)


def test_array_inputs_with_mixed_irradiance_conditions():
    dhi = np.array([0.0, 200.0, 100.0, 100.0, 0.0])
    ghi = np.array([0.0, 200.0, 200.0, 400.0, 800.0])
    expected = np.array([
        0.0,
        150.0,
        75.0 * (1 + 3 / 32) * (1 + 9 * np.sqrt(3) / 32),
        75.0 * (1 + 15 / 128) * (1 + 45 * np.sqrt(3) / 128),
        0.0,
    ])
    result = klucher(60, 180, dhi, ghi, 60, 180)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_array_incidence_front_edge_and_back():
    solar_azimuth = np.array([180.0, 90.0, 0.0])
    horizon_adjusted = 100.0 * (1 + 3 * np.sqrt(2) / 16)
    expected = horizon_adjusted * np.array([1.75, 1.0, 1.0])
    result = klucher(90, 180, 200.0, 400.0, 90, solar_azimuth)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_broadcast_surface_tilts_and_irradiance():
    surface_tilt = np.array([[0.0], [60.0], [90.0]])
    dhi = np.array([100.0, 200.0])
    ghi = np.array([200.0, 200.0])
    expected = np.array([
        [100.0, 200.0],
        [75.0 * (1 + 3 / 32), 150.0],
        [50.0 * (1 + 3 * np.sqrt(2) / 16), 100.0],
    ])
    result = klucher(surface_tilt, 180, dhi, ghi, 0, 180)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_missing_global_irradiance_uses_isotropic_factor():
    result = klucher(60, 180, 100.0, np.nan, 60, 180)
    assert result == pytest.approx(75.0)


def test_missing_diffuse_irradiance_propagates_nan():
    result = klucher(60, 180, np.nan, 500.0, 60, 180)
    assert np.isnan(result)
