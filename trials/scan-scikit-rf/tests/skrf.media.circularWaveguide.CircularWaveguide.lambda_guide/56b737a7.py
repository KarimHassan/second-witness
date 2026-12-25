import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

C = 299792458.0  # speed of light in vacuum, m/s

# Bessel roots: p'_mn (zeros of Jm') for TE modes, p_mn (zeros of Jm) for TM modes
ROOTS = {
    ("te", 1, 1): 1.8411837813,
    ("te", 2, 1): 3.0542369282,
    ("te", 0, 1): 3.8317059702,
    ("te", 1, 2): 5.3314427735,
    ("tm", 0, 1): 2.4048255577,
    ("tm", 1, 1): 3.8317059702,
    ("tm", 0, 2): 5.5200781103,
}


def expected_lambda_guide(f, r, root, ep_r=1.0, mu_r=1.0):
    # k = 2*pi*f*sqrt(ep_r*mu_r)/c ; kc = root/r
    # beta = sqrt(k^2 - kc^2) ; lambda_g = 2*pi/beta
    k = 2 * np.pi * np.asarray(f) * np.sqrt(ep_r * mu_r) / C
    kc = root / r
    return 2 * np.pi / np.sqrt(k**2 - kc**2)


def cutoff(r, root, ep_r=1.0, mu_r=1.0):
    # fc = root*c / (2*pi*r*sqrt(ep_r*mu_r))
    return root * C / (2 * np.pi * r * np.sqrt(ep_r * mu_r))


def test_te11_hand_computed_value():
    freq = Frequency(10, 10, 1, unit="GHz")
    wg = CircularWaveguide(freq, r=0.01, mode_type="te", m=1, n=1)
    # k0 = 2*pi*1e10/299792458 = 209.5845 ; kc = 1.84118/0.01 = 184.1184
    # beta = sqrt(43925.66 - 33899.58) = 100.130 ; 2*pi/beta = 0.062750 m
    np.testing.assert_allclose(wg.lambda_guide, 0.062750, rtol=1e-4)


@pytest.mark.parametrize("mode", list(ROOTS))
def test_lossless_modes_match_dispersion_relation(mode):
    mode_type, m, n = mode
    r = 0.01
    fc = cutoff(r, ROOTS[mode])
    freq = Frequency(1.1 * fc, 2.0 * fc, 11, unit="Hz")
    wg = CircularWaveguide(freq, r=r, mode_type=mode_type, m=m, n=n)
    # 2*pi/sqrt((2*pi*f/c)^2 - (root/r)^2)
    expected = expected_lambda_guide(freq.f, r, ROOTS[mode])
    np.testing.assert_allclose(wg.lambda_guide, expected, rtol=1e-6)


@pytest.mark.parametrize("ep_r, mu_r", [(2.2, 1.0), (1.0, 1.5), (4.0, 2.0)])
def test_filled_guide(ep_r, mu_r):
    r = 0.005
    root = ROOTS[("te", 1, 1)]
    fc = cutoff(r, root, ep_r, mu_r)
    freq = Frequency(1.2 * fc, 1.8 * fc, 7, unit="Hz")
    wg = CircularWaveguide(freq, r=r, ep_r=ep_r, mu_r=mu_r)
    # 2*pi/sqrt((2*pi*f*sqrt(ep_r*mu_r)/c)^2 - (1.84118/r)^2)
    expected = expected_lambda_guide(freq.f, r, root, ep_r, mu_r)
    np.testing.assert_allclose(wg.lambda_guide, expected, rtol=1e-6)


@pytest.mark.parametrize("rho", [None, 1.7e-8, 1e-5])
def test_equals_two_pi_over_beta(rho):
    freq = Frequency(88, 110, 101, unit="GHz")
    wg = CircularWaveguide(freq, r=0.5 * 2.39e-3, rho=rho)
    # lambda_g = 2*pi/beta, beta = Im(gamma)
    expected = 2 * np.pi / np.imag(wg.gamma)
    np.testing.assert_allclose(wg.lambda_guide, expected, rtol=1e-12)


def test_phase_advances_two_pi_over_one_guide_wavelength():
    freq = Frequency(88, 110, 11, unit="GHz")
    wg = CircularWaveguide(freq, r=0.5 * 2.39e-3)
    # phase = beta * lambda_g = 2*pi
    phase = np.imag(wg.gamma) * wg.lambda_guide
    np.testing.assert_allclose(phase, 2 * np.pi, rtol=1e-12)


def test_result_is_real_positive_with_one_value_per_frequency():
    freq = Frequency(88, 110, 23, unit="GHz")
    wg = CircularWaveguide(freq, r=0.5 * 2.39e-3)
    result = np.asarray(wg.lambda_guide)
    assert result.shape == (23,)  # npoints = 23
    assert np.isrealobj(result)  # 2*pi / real beta
    assert np.all(result > 0)


def test_longer_than_unbounded_wavelength_and_decreasing():
    freq = Frequency(88, 110, 23, unit="GHz")
    wg = CircularWaveguide(freq, r=0.5 * 2.39e-3)
    result = wg.lambda_guide
    # beta < k0, so lambda_g > c/f
    assert np.all(result > C / freq.f)
    # beta rises with f, so lambda_g falls
    assert np.all(np.diff(result) < 0)


def test_approaches_free_space_wavelength_far_above_cutoff():
    freq = Frequency(1000, 1000, 1, unit="GHz")
    wg = CircularWaveguide(freq, r=0.05)
    # fc = 1.84118*c/(2*pi*0.05) = 1.757 GHz, (fc/f)^2/2 = 1.5e-6
    # lambda_g ~ c/f = 299792458/1e12 = 2.99792458e-4 m
    np.testing.assert_allclose(wg.lambda_guide, 2.99792458e-4, rtol=1e-5)

# LOOKS WRONG: the `rho` property is documented as "conductivity of sidewalls in ohm*m", but I would expect "resistivity", since ohm*m is the unit of resistivity and the constructor calls it that.
# LOOKS WRONG: the class table equates the longitudinal wave number k_z with `gamma`, but I would expect gamma = j*k_z (alpha + j*beta), since `lambda_guide` uses beta as the phase part of propagation.
# LOOKS WRONG: the class table lists transverse wave numbers k_x (a) and k_y (b), but I would expect only a radial cut-off wave number, since a circular guide has no a or b sides.

# NOT SETTLED: below cutoff, beta is zero for lossless walls and may be small or ill-defined with lossy walls; should `lambda_guide` return infinity, NaN or a finite value there?
