# generated: haiku / doc-only / irradiance.klucher
import itertools

import numpy as np
import pytest

from pvlib.irradiance import klucher


def test_zero_dhi_gives_zero_diffuse():
    # I_d = DHI * (...) = 0 * (...) = 0, for any geometry. F' = 1 - (0/500)^2 = 1, finite.
    out = klucher(30.0, 180.0, 0.0, 500.0, 40.0, 150.0)
    assert out == pytest.approx(0.0, abs=1e-12)


def test_horizontal_surface_closed_form():
    # Tilt 0: cos(0)=1, sin(0)=0, so first factor = (1+1)/2 * (1+0) = 1.
    # Angle of incidence equals zenith, theta = 60 deg, so cos^2(theta) = 0.25.
    # sin^3(60 deg) = (sqrt(3)/2)^3 = 0.6495190528.
    # F' = 1 - (100/500)^2 = 0.96.
    # Second factor = 1 + 0.96 * 0.25 * 0.6495190528 = 1 + 0.1558845727 = 1.1558845727.
    # I_d = 100 * 1 * 1.1558845727 = 115.58845727.
    out = klucher(0.0, 0.0, 100.0, 500.0, 60.0, 0.0)
    assert out == pytest.approx(115.58845727, rel=1e-8)


def test_overcast_limit_is_isotropic_tilt_factor():
    # DHI = GHI gives F' = 1 - 1 = 0, so both correction terms vanish:
    # I_d = DHI * (1 + cos(beta)) / 2.
    # Tilt 60: (1 + 0.5)/2 = 0.75; I_d = 100 * 0.75 = 75.
    out = klucher(60.0, 180.0, 100.0, 100.0, 30.0, 180.0)
    assert out == pytest.approx(75.0, rel=1e-12)
    # Vertical tilt 90: (1 + 0)/2 = 0.5; I_d = 200 * 0.5 = 100.
    out_vert = klucher(90.0, 0.0, 200.0, 200.0, 45.0, 90.0)
    assert out_vert == pytest.approx(100.0, rel=1e-12)


def test_full_expression_normal_incidence():
    # Tilt 60, surface azimuth 180 (south), sun azimuth 180, zenith 60.
    # cos(theta) = cos60*cos60 + sin60*sin60*cos(0) = cos(60-60) = 1, so theta = 0 and cos^2(theta) = 1.
    # sin^3(beta/2) = sin^3(30 deg) = 0.5^3 = 0.125.
    # sin^3(theta_z) = sin^3(60 deg) = 0.6495190528.
    # DHI = 100, GHI = 200 -> F' = 1 - (0.5)^2 = 0.75.
    # Factor 1 = (1 + cos60)/2 = 0.75.
    # Factor 2 = 1 + 0.75*0.125 = 1.09375.
    # Factor 3 = 1 + 0.75*1*0.6495190528 = 1.4871392896.
    # I_d = 100 * 0.75 * 1.09375 * 1.4871392896 = 82.03125 * 1.4871392896 = 121.9918948.
    out = klucher(60.0, 180.0, 100.0, 200.0, 60.0, 180.0)
    assert out == pytest.approx(121.9918948, rel=1e-7)


def test_grazing_incidence_removes_circumsolar_term():
    # Tilt 90, surface azimuth 0, sun azimuth 90, zenith 60.
    # cos(theta) = cos90*cos60 + sin90*sin60*cos(90 deg) = 0, so theta = 90 deg and cos^2(theta) = 0.
    # Factor 3 = 1 + F' * 0 * sin^3(60) = 1, which removes the sin^3(theta_z) term.
    # Factor 1 = (1 + cos90)/2 = 0.5.
    # Factor 2 = 1 + F' * sin^3(45 deg); F' = 1 - (100/200)^2 = 0.75,
    #   sin^3(45 deg) = (0.70710678)^3 = 0.35355339, so Factor 2 = 1 + 0.26516504 = 1.26516504.
    # I_d = 100 * 0.5 * 1.26516504 = 63.258252.
    out = klucher(90.0, 0.0, 100.0, 200.0, 60.0, 90.0)
    assert out == pytest.approx(63.258252, rel=1e-7)


def test_scaling_dhi_and_ghi_together_scales_output():
    # F' depends only on DHI/GHI, so doubling both DHI and GHI leaves F' unchanged
    # and doubles I_d (I_d is linear in DHI at fixed F').
    base = klucher(40.0, 200.0, 100.0, 500.0, 35.0, 220.0)
    doubled = klucher(40.0, 200.0, 200.0, 1000.0, 35.0, 220.0)
    assert doubled == pytest.approx(2.0 * base, rel=1e-12)


def test_vectorized_inputs_match_scalar_calls():
    tilts = np.array([0.0, 30.0, 60.0, 90.0])
    azimuths = np.array([0.0, 90.0, 180.0, 270.0])
    dhi = np.array([50.0, 100.0, 150.0, 200.0])
    ghi = np.array([300.0, 400.0, 500.0, 600.0])
    zeniths = np.array([10.0, 30.0, 50.0, 70.0])
    sun_az = np.array([45.0, 135.0, 225.0, 315.0])

    vec = klucher(tilts, azimuths, dhi, ghi, zeniths, sun_az)
    vec = np.asarray(vec)
    assert vec.shape == tilts.shape

    scalar = np.array([
        klucher(tilts[i], azimuths[i], dhi[i], ghi[i], zeniths[i], sun_az[i])
        for i in range(tilts.size)
    ])
    assert np.allclose(vec, scalar, rtol=1e-12, atol=0.0)


def test_output_nonnegative_over_grid():
    # With 0 <= DHI <= GHI, F' lies in [0, 1], and every factor in the expression
    # is non-negative, so I_d must be non-negative.
    tilts = np.arange(0.0, 181.0, 30.0)
    surf_az = np.arange(0.0, 361.0, 45.0)
    zeniths = np.arange(0.0, 91.0, 15.0)
    sun_az = np.arange(0.0, 361.0, 45.0)
    combos = list(itertools.product(tilts, surf_az, zeniths, sun_az))
    arr = np.array(combos)
    out = np.asarray(klucher(
        arr[:, 0], arr[:, 1],
        np.full(arr.shape[0], 100.0), np.full(arr.shape[0], 300.0),
        arr[:, 2], arr[:, 3],
    ))
    assert np.all(np.isfinite(out))
    assert np.all(out >= -1e-12)
