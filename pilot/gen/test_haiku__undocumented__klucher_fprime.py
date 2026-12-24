# generated: haiku / undocumented / klucher-fprime
# Reference: Klucher (1979) defines F = 1 - (DHI/GHI)**2. The function under test uses F = 1 - DHI/GHI.
# These tests follow the published form, so tests that depend on F will fail until that is corrected.
import numpy as np
import pytest

from pvlib.irradiance import klucher


def _reference_klucher(tilt, az, dhi, ghi, zen, sazi):
    tilt = np.asarray(tilt, dtype=float)
    az = np.asarray(az, dtype=float)
    dhi = np.asarray(dhi, dtype=float)
    ghi = np.asarray(ghi, dtype=float)
    zen = np.asarray(zen, dtype=float)
    sazi = np.asarray(sazi, dtype=float)

    beta = np.radians(tilt)
    z = np.radians(zen)

    cos_aoi = (np.cos(z) * np.cos(beta)
               + np.sin(z) * np.sin(beta) * np.cos(np.radians(sazi - az)))
    cos_aoi = np.maximum(cos_aoi, 0.0)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.divide(dhi, ghi)
    F = np.where(ghi > 0, 1.0 - ratio ** 2, 0.0)

    term1 = 0.5 * (1.0 + np.cos(beta))
    term2 = 1.0 + F * np.sin(beta / 2.0) ** 3
    term3 = 1.0 + F * cos_aoi ** 2 * np.sin(z) ** 3
    return dhi * term1 * term2 * term3


def test_horizontal_surface_matches_hand_value():
    # tilt 0: term1 = term2 = 1, cos(AOI) = cos(zenith).
    # F = 1 - (200/1000)^2 = 0.96; term3 = 1 + 0.96 * cos^2(60) * sin^3(60)
    # poa = 200 * term3 = 231.1769
    result = klucher(0.0, 180.0, 200.0, 1000.0, 60.0, 180.0)
    assert float(result) == pytest.approx(231.1769, abs=1e-3)


def test_isotropic_limit_dhi_equals_ghi():
    # DHI == GHI gives F = 0, so only term1 remains: DHI * (1 + cos(tilt)) / 2
    tilt = 30.0
    expected = 500.0 * 0.5 * (1.0 + np.cos(np.radians(tilt)))
    result = klucher(tilt, 180.0, 500.0, 500.0, 40.0, 90.0)
    assert float(result) == pytest.approx(expected, rel=1e-12)


def test_sun_facing_tilted_surface_matches_reference():
    # Sun is directly on the surface (AOI = 0), so cos_tt = 1
    result = klucher(30.0, 180.0, 200.0, 400.0, 30.0, 180.0)
    expected = _reference_klucher(30.0, 180.0, 200.0, 400.0, 30.0, 180.0)
    assert float(result) == pytest.approx(float(expected), rel=1e-9)


def test_backside_sun_is_clipped_to_zero_aoi_term():
    # AOI > 90 deg, so cos_tt is clipped to 0 and term3 = 1.
    # tilt 60, zenith 80, sun on the opposite side: poa = dhi * term1 * term2
    # term1 = 0.5 * (1 + cos 60) = 0.75
    # F = 1 - (100/300)^2 = 8/9; term2 = 1 + (8/9) * sin^3(30) = 1 + 1/9
    # poa = 100 * 0.75 * (10/9) = 250/3
    result = klucher(60.0, 0.0, 100.0, 300.0, 80.0, 180.0)
    assert float(result) == pytest.approx(250.0 / 3.0, rel=1e-9)


def test_zero_dhi_gives_zero():
    result = klucher(30.0, 180.0, 0.0, 800.0, 40.0, 150.0)
    assert float(result) == pytest.approx(0.0, abs=1e-12)


def test_zero_ghi_and_dhi_gives_zero_not_nan_scalar():
    # Scalar path: 0/0 must not propagate NaN
    result = klucher(30.0, 180.0, 0.0, 0.0, 40.0, 150.0)
    assert np.isfinite(float(result))
    assert float(result) == pytest.approx(0.0, abs=1e-12)


def test_zero_ghi_and_dhi_gives_zero_not_nan_array():
    dhi = np.array([0.0, 0.0, 100.0])
    ghi = np.array([0.0, 500.0, 500.0])
    result = np.asarray(klucher(30.0, 180.0, dhi, ghi, 40.0, 150.0))
    assert np.all(np.isfinite(result))
    assert result[0] == pytest.approx(0.0, abs=1e-12)


_TILTS = np.array([0.0, 15.0, 45.0, 90.0, 135.0, 180.0])
_ZENITHS = np.array([0.0, 20.0, 60.0, 85.0])
_AZ_OFFSETS = np.array([0.0, 60.0, 150.0, 180.0])


def _grid():
    tilt, zen, offset = np.meshgrid(_TILTS, _ZENITHS, _AZ_OFFSETS, indexing='ij')
    tilt = tilt.ravel()
    zen = zen.ravel()
    offset = offset.ravel()
    az = np.full_like(tilt, 180.0)
    sazi = az + offset
    ghi = np.full_like(tilt, 600.0)
    ratios = np.resize(np.array([0.1, 0.5, 0.9, 1.0]), tilt.size)
    dhi = ghi * ratios
    return tilt, az, dhi, ghi, zen, sazi


def test_array_matches_reference_over_grid():
    tilt, az, dhi, ghi, zen, sazi = _grid()
    result = np.asarray(klucher(tilt, az, dhi, ghi, zen, sazi))
    expected = _reference_klucher(tilt, az, dhi, ghi, zen, sazi)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_scalar_calls_agree_with_array_call():
    tilt, az, dhi, ghi, zen, sazi = _grid()
    vector = np.asarray(klucher(tilt, az, dhi, ghi, zen, sazi))
    scalars = np.array([
        float(klucher(t, a, d, g, z, s))
        for t, a, d, g, z, s in zip(tilt, az, dhi, ghi, zen, sazi)
    ])
    np.testing.assert_allclose(scalars, vector, rtol=1e-9, atol=1e-9)


def test_result_is_nonnegative_and_within_bounds():
    # With F in [0, 1], term2 and term3 both lie in [1, 2].
    tilt, az, dhi, ghi, zen, sazi = _grid()
    result = np.asarray(klucher(tilt, az, dhi, ghi, zen, sazi))
    term1 = 0.5 * (1.0 + np.cos(np.radians(tilt)))
    lower = dhi * term1
    upper = 4.0 * dhi * term1
    assert np.all(result >= 0.0)
    assert np.all(result >= lower - 1e-9)
    assert np.all(result <= upper + 1e-9)
