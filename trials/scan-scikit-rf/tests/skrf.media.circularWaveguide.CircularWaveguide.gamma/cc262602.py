import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

C0 = 299792458.0  # speed of light in vacuum, m/s
R = 0.01  # waveguide radius, m

# Zeros of the Bessel function J_m (TM modes) and of its derivative J_m' (TE modes)
P_TE11 = 1.8411837813
P_TE21 = 3.0542369282
P_TE01 = 3.8317059702
P_TM01 = 2.4048255577
P_TM11 = 3.8317059702


def single(f_ghz):
    return Frequency(f_ghz, f_ghz, 1, unit="ghz")


def k0(f_hz, ep_r=1, mu_r=1):
    # k0 = 2*pi*f*sqrt(ep_r*mu_r)/c
    return 2 * np.pi * f_hz * np.sqrt(ep_r * mu_r + 0j) / C0


@pytest.mark.parametrize(
    "mode_type, m, n, root, f_ghz, approx",
    [
        # sqrt((1.8411837813/0.01)^2 - 314.3768^2) = sqrt(33899.58 - 98832.74) = j254.82
        ("te", 1, 1, P_TE11, 15, 254.82),
        # sqrt((2.4048255577/0.01)^2 - 314.3768^2) = sqrt(57831.86 - 98832.74) = j202.49
        ("tm", 0, 1, P_TM01, 15, 202.49),
        # sqrt((3.0542369282/0.01)^2 - 419.1690^2) = sqrt(93283.63 - 175702.66) = j287.09
        ("te", 2, 1, P_TE21, 20, 287.09),
        # sqrt((3.8317059702/0.01)^2 - 523.9613^2) = sqrt(146819.71 - 274535.40) = j357.37
        ("te", 0, 1, P_TE01, 25, 357.37),
        # sqrt((3.8317059702/0.01)^2 - 523.9613^2) = sqrt(146819.71 - 274535.40) = j357.37
        ("tm", 1, 1, P_TM11, 25, 357.37),
    ],
)
def test_gamma_propagating_is_positive_imaginary(mode_type, m, n, root, f_ghz, approx):
    wg = CircularWaveguide(single(f_ghz), r=R, mode_type=mode_type, m=m, n=n)
    # j*sqrt(k0^2 - kc^2), kc = root/r
    expected = 1j * np.sqrt(k0(f_ghz * 1e9).real ** 2 - (root / R) ** 2)
    assert expected.imag == pytest.approx(approx, abs=0.01)
    np.testing.assert_allclose(wg.gamma, [expected], rtol=1e-7, atol=1e-7)


def test_gamma_below_cutoff_is_positive_real():
    wg = CircularWaveguide(single(5), r=R, mode_type="te", m=1, n=1)
    # sqrt(184.1184^2 - 104.7923^2) = sqrt(33899.58 - 10981.42) = 151.39
    expected = np.sqrt((P_TE11 / R) ** 2 - k0(5e9).real ** 2)
    assert expected == pytest.approx(151.39, abs=0.01)
    np.testing.assert_allclose(wg.gamma, [expected], rtol=1e-7, atol=1e-7)


def test_gamma_sweep_across_cutoff():
    freq = Frequency(5, 15, 3, unit="ghz")  # 5, 10, 15 GHz; TE11 cutoff is 8.785 GHz
    wg = CircularWaveguide(freq, r=R, mode_type="te", m=1, n=1)
    f = np.array([5e9, 10e9, 15e9])
    # sqrt(kc^2 - k0^2): 151.39, j sqrt(43925.66 - 33899.58) = j100.13, j254.82
    expected = np.sqrt((P_TE11 / R) ** 2 - k0(f) ** 2)
    np.testing.assert_allclose(wg.gamma, expected, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize(
    "ep_r, mu_r, approx",
    [
        # sqrt(33899.58 - 43925.66*2.2) = sqrt(33899.58 - 96636.46) = j250.47
        (2.2, 1, 250.47),
        # sqrt(33899.58 - 43925.66*2*1.5) = sqrt(33899.58 - 131776.98) = j312.85
        (2, 1.5, 312.85),
    ],
)
def test_gamma_lossless_filling(ep_r, mu_r, approx):
    wg = CircularWaveguide(single(10), r=R, ep_r=ep_r, mu_r=mu_r)
    expected = 1j * np.sqrt(k0(10e9, ep_r, mu_r).real ** 2 - (P_TE11 / R) ** 2)
    assert expected.imag == pytest.approx(approx, abs=0.01)
    np.testing.assert_allclose(wg.gamma, [expected], rtol=1e-7, atol=1e-7)


def test_gamma_lossy_dielectric():
    ep_r = 2.2 - 0.022j
    wg = CircularWaveguide(single(10), r=R, ep_r=ep_r)
    # sqrt(33899.58 - 43925.66*(2.2 - 0.022j)) = sqrt(-62736.88 + 966.36j)
    # ~= 966.36/(2*250.47) + j250.47 = 1.93 + j250.48
    expected = np.sqrt((P_TE11 / R) ** 2 - k0(10e9, ep_r) ** 2)
    assert expected.real == pytest.approx(1.93, abs=0.01)
    assert expected.imag == pytest.approx(250.48, abs=0.01)
    np.testing.assert_allclose(wg.gamma, [expected], rtol=1e-7)


def test_gamma_wall_loss_is_added():
    freq = Frequency(12, 18, 4, unit="ghz")
    lossless = CircularWaveguide(freq, r=R)
    lossy = CircularWaveguide(freq, r=R, rho=1.7e-8)
    f = np.array([12e9, 14e9, 16e9, 18e9])
    # gamma = sqrt(kc^2 - k0^2) + alpha_c
    expected = np.sqrt((P_TE11 / R) ** 2 - k0(f) ** 2) + lossy.alpha_c
    np.testing.assert_allclose(lossy.gamma, expected, rtol=1e-7)
    assert np.all(np.real(lossy.gamma - lossless.gamma) > 0)


# LOOKS WRONG: gamma is called the longitudinal wave number k_z = sqrt(kc^2 - k0^2), I would expect gamma = j*k_z with k_z = sqrt(k0^2 - kc^2), because the stated expression is imaginary for propagating modes and so is the propagation constant, not the wave number.
# LOOKS WRONG: the rho property says "conductivity of sidewalls in ohm*m", I would expect "resistivity", because ohm*m is the unit of resistivity and the constructor calls it resistivity.
# LOOKS WRONG: the class table lists transverse wave numbers kx and ky, I would expect only the cut-off (radial) wave number kc, because kx and ky belong to rectangular geometry.

# NOT SETTLED: the sign convention for complex ep_r and mu_r is not stated; should a lossy material have a negative imaginary part (e^{+jwt}), as these tests assume?
# NOT SETTLED: below cutoff with finite rho, should alpha_c still be added to gamma, and what value should it take for an evanescent mode?
