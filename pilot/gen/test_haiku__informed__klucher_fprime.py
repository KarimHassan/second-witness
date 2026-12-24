# generated: haiku / informed / klucher-fprime
import numpy as np
import pytest

from pvlib.irradiance import klucher


def test_isotropic_sky_when_ghi_equals_dhi():
    # F' = 1 - (DHI/GHI)^2 = 1 - 1 = 0, so term2 = term3 = 1.
    # term1 = 0.5 * (1 + cos 30) = 0.5 + sqrt(3)/4
    # I_d = 100 * (0.5 + sqrt(3)/4) = 50 + 25*sqrt(3) = 93.30127018922193
    result = klucher(30.0, 180.0, 100.0, 100.0, 40.0, 180.0)
    expected = 50.0 + 25.0 * np.sqrt(3.0)  # 93.30127018922193
    assert result == pytest.approx(expected, rel=1e-12)


def test_zero_dhi_gives_zero():
    # DHI = 0 multiplies every term, so I_d = 0 * (...) = 0.
    result = klucher(30.0, 180.0, 0.0, 500.0, 40.0, 180.0)
    assert result == pytest.approx(0.0, abs=1e-12)


def test_zero_over_zero_gives_zero_and_is_finite():
    # DHI = GHI = 0: F' is undefined, but DHI = 0 multiplies it away.
    # I_d = 0 * (...) = 0, and the result must be finite.
    result = klucher(30.0, 180.0, 0.0, 0.0, 40.0, 180.0)
    assert np.isfinite(result)
    assert result == pytest.approx(0.0, abs=1e-12)


def test_horizontal_surface_anisotropy_term():
    # Tilt 0: term1 = 1, term2 = 1 + F*sin^3(0) = 1.
    # cos(theta) = cos(zenith) = cos 60 = 0.5, so cos^2(theta) = 0.25.
    # sin(60)^3 = (sqrt(3)/2)^3 = 3*sqrt(3)/8.
    # F' = 1 - (100/500)^2 = 1 - 0.04 = 0.96.
    # term3 = 1 + 0.96 * 0.25 * 3*sqrt(3)/8 = 1 + 0.09*sqrt(3)
    # I_d = 100 * 1 * 1 * (1 + 0.09*sqrt(3)) = 100 + 9*sqrt(3) = 115.58845726811989
    result = klucher(0.0, 180.0, 100.0, 500.0, 60.0, 180.0)
    expected = 100.0 + 9.0 * np.sqrt(3.0)  # 115.58845726811989
    assert result == pytest.approx(expected, rel=1e-12)


def test_sun_overhead_with_tilted_surface():
    # Zenith 0: sin(zenith) = 0, so term3 = 1.
    # cos(theta) = cos(60) = 0.5, which does not affect term3 here.
    # term1 = 0.5 * (1 + cos 60) = 0.75
    # F' = 1 - (200/400)^2 = 0.75
    # term2 = 1 + 0.75 * sin^3(30) = 1 + 0.75 * (0.5)^3 = 1 + 0.09375 = 1.09375
    # I_d = 200 * 0.75 * 1.09375 * 1 = 164.0625
    result = klucher(60.0, 180.0, 200.0, 400.0, 0.0, 180.0)
    assert result == pytest.approx(164.0625, rel=1e-12)


def test_general_geometry_matches_equation():
    # Surface tilt 90, facing sun azimuth, sun zenith 60:
    #   cos(theta) = sin(60) = sqrt(3)/2, so cos^2(theta) = 3/4
    # term1 = 0.5 * (1 + cos 90) = 0.5
    # F' = 1 - (100/200)^2 = 0.75
    # term2 = 1 + 0.75 * sin^3(45) = 1 + 0.75 * (sqrt(2)/2)^3 = 1 + 3*sqrt(2)/16
    # term3 = 1 + 0.75 * (3/4) * sin^3(60) = 1 + 0.5625 * 3*sqrt(3)/8 = 1 + 27*sqrt(3)/128
    # I_d = 100 * 0.5 * (1 + 3*sqrt(2)/16) * (1 + 27*sqrt(3)/128) ~= 86.36994
    result = klucher(90.0, 180.0, 100.0, 200.0, 60.0, 180.0)
    expected = 50.0 * (1.0 + 3.0 * np.sqrt(2.0) / 16.0) * (
        1.0 + 27.0 * np.sqrt(3.0) / 128.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_sun_behind_surface_uses_squared_cos_theta():
    # Same numbers as test_general_geometry_matches_equation, but the sun
    # azimuth is flipped to 180 deg from a surface facing north (azimuth 0).
    #   cos(theta) = sin(60) * cos(180) = -sqrt(3)/2, so cos^2(theta) = 3/4
    # The documented equation uses cos^2(theta) with no clipping, so the
    # result equals the value in test_general_geometry_matches_equation:
    # I_d = 50 * (1 + 3*sqrt(2)/16) * (1 + 27*sqrt(3)/128) ~= 86.36994
    result = klucher(90.0, 0.0, 100.0, 200.0, 60.0, 180.0)
    expected = 50.0 * (1.0 + 3.0 * np.sqrt(2.0) / 16.0) * (
        1.0 + 27.0 * np.sqrt(3.0) / 128.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_array_input_matches_scalar_calls():
    tilt = np.array([0.0, 30.0, 60.0, 90.0])
    surf_az = np.full(4, 180.0)
    zen = np.array([60.0, 40.0, 0.0, 60.0])
    sun_az = np.full(4, 180.0)
    dhi = np.array([100.0, 100.0, 200.0, 100.0])
    ghi = np.array([500.0, 100.0, 400.0, 200.0])

    arr = np.asarray(klucher(tilt, surf_az, dhi, ghi, zen, sun_az),
                     dtype=float)
    scalars = np.array([
        float(klucher(t, a, d, g, z, s))
        for t, a, d, g, z, s in zip(tilt, surf_az, dhi, ghi, zen, sun_az)
    ])

    assert arr.shape == (4,)
    np.testing.assert_allclose(arr, scalars, rtol=1e-12)


def test_output_nonnegative_and_finite_on_grid():
    # For 0 <= DHI <= GHI, F' is in [0, 1]. term1 >= 0 and term2, term3 >= 1,
    # so every output must be finite and non-negative.
    tilt, zen, ratio, sun_az = np.meshgrid(
        np.linspace(0.0, 90.0, 5),
        np.linspace(0.0, 85.0, 5),
        np.linspace(0.0, 1.0, 5),
        np.linspace(0.0, 360.0, 4),
        indexing='ij')
    ghi = 500.0
    dhi = ratio * ghi
    out = klucher(tilt, np.zeros_like(tilt), dhi, ghi, zen, sun_az)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)
