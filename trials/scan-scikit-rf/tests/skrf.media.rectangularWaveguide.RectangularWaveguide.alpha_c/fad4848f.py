import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

C0 = 299792458.0
MU0 = 1.25663706212e-6
ETA0 = MU0 * C0  # 376.7303 ohm
A = 2.54e-3
B = 1.27e-3
RHO_CU = 1 / 58e6


def band(start=75, stop=110, npoints=8):
    return Frequency(start, stop, npoints, unit="GHz")


def rs(f, rho=RHO_CU, mu_r=1.0):
    # smooth bulk conductor: Rs = sqrt(pi f mu0 mu_r rho)
    return np.sqrt(np.pi * f * MU0 * mu_r * rho)


def expected_alpha(f, a, b, rs_a, rs_b, m=1, n=0, ep_r=1.0, mu_r=1.0):
    # fc = c / (2 sqrt(ep_r mu_r)) * sqrt((m/a)^2 + (n/b)^2)
    # alpha = (Rs_a + 2b/a x^2 Rs_b) / (eta b sqrt(1 - x^2)), x = fc/f
    fc = C0 / (2 * np.sqrt(ep_r * mu_r)) * np.hypot(m / a, n / b)
    x2 = (fc / f) ** 2
    eta = ETA0 * np.sqrt(mu_r / ep_r)
    return (rs_a + 2 * b / a * x2 * rs_b) / (eta * b * np.sqrt(1 - x2))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_te10_copper_hand_value():
    wg = RectangularWaveguide(band(100, 110, 2), a=A, b=B)
    # fc = 59.01426 GHz, x^2 = 0.348268, Rs(100 GHz) = 0.0825022 ohm
    # num = 0.0825022 * (1 + 0.348268) = 0.111235
    # den = 376.7303 * 0.00127 * sqrt(0.651732) = 0.386250
    # alpha = 0.287987 Np/m
    assert np.real(wg.alpha_c[0]) == pytest.approx(0.287987, rel=1e-4)


def test_te10_over_band():
    freq = band()
    wg = RectangularWaveguide(freq, a=A, b=B)
    assert np.shape(wg.alpha_c) == (8,)
    # documented formula with Rs_a = Rs_b = Rs(copper)
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f), rs(freq.f)))


def test_docstring_smooth_copper_wr65():
    wg = RectangularWaveguide(band(110, 170, 61), a=1.6510e-3, b=0.8255e-3)
    # fc = 90.79 GHz; at 170 GHz alpha = 0.5258 Np/m
    # 0.5258 * 8.686 = 4.57 dB/m, documented as 4.6 dB/m
    assert 20 * np.log10(np.e) * np.real(wg.alpha_c[-1]) == pytest.approx(4.6, abs=0.05)


def test_default_height_is_half_width():
    freq = band()
    wg = RectangularWaveguide(freq, a=A)
    # b = a/2 = 1.27e-3 m
    check(wg.alpha_c, expected_alpha(freq.f, A, A / 2, rs(freq.f), rs(freq.f)))


def test_non_half_height():
    freq = band()
    b = 0.5e-3
    wg = RectangularWaveguide(freq, a=A, b=b)
    # 2b/a = 0.393701
    check(wg.alpha_c, expected_alpha(freq.f, A, b, rs(freq.f), rs(freq.f)))


def test_te20():
    freq = band(130, 170, 5)
    wg = RectangularWaveguide(freq, a=A, b=B, m=2, n=0)
    # fc = c/a = 118.0285 GHz
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f), rs(freq.f), m=2))


def test_te01_hand_value():
    wg = RectangularWaveguide(band(150, 170, 3), a=A, b=B, m=0, n=1)
    # TE01 is TE10 of the guide turned by 90 degrees: a and b swap roles.
    # fc = c/(2b) = 118.0285 GHz, x^2 = 0.619144, Rs(150 GHz) = 0.101044
    # num = 0.101044 * (1 + 2*a/b * 0.619144) = 0.101044 * 3.476576 = 0.351287
    # den = 376.7303 * 0.00254 * sqrt(0.380856) = 0.590533
    # alpha = 0.59487 Np/m
    assert np.real(wg.alpha_c[0]) == pytest.approx(0.59487, rel=1e-4)


def test_te01_equals_te10_of_rotated_guide():
    freq = band(130, 170, 5)
    wall_1 = {"sigma": 58e6}
    wall_2 = {"sigma": 15e6}
    te01 = RectangularWaveguide(freq, a=A, b=B, m=0, n=1, wall_a=wall_1, wall_b=wall_2)
    te10 = RectangularWaveguide(freq, a=B, b=A, m=1, n=0, wall_a=wall_2, wall_b=wall_1)
    check(te01.alpha_c, te10.alpha_c)


@pytest.mark.parametrize("mode_type", ["te", "tm"])
def test_other_modes_fall_back_to_formula(mode_type):
    freq = band(150, 190, 5)
    wg = RectangularWaveguide(freq, a=A, b=B, m=1, n=1, mode_type=mode_type,
                              model="marcuvitz")
    # fc = c/2 * sqrt(1/a^2 + 1/b^2) = 131.96 GHz
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f), rs(freq.f), m=1, n=1))


def test_separate_wall_materials():
    freq = band()
    wg = RectangularWaveguide(freq, a=A, b=B, wall_a={"sigma": 58e6},
                              wall_b={"sigma": 14.5e6})
    # Rs_b = Rs(1/14.5e6) = 2 * Rs_a
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f), 2 * rs(freq.f)))


@pytest.mark.parametrize("which", ["wall_a", "wall_b"])
def test_one_wall_pair_given_other_from_rho(which):
    freq = band()
    wg = RectangularWaveguide(freq, a=A, b=B, rho=RHO_CU, **{which: {"sigma": 14.5e6}})
    rs_a = rs(freq.f) * (2 if which == "wall_a" else 1)
    rs_b = rs(freq.f) * (2 if which == "wall_b" else 1)
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs_a, rs_b))


def test_magnetic_wall():
    freq = band()
    wall = {"sigma": 14.5e6, "mu_r": 4}
    wg = RectangularWaveguide(freq, a=A, b=B, wall_a=wall, wall_b=wall)
    # Rs = sqrt(pi f mu0 * 4 / 14.5e6)
    wall_rs = rs(freq.f, 1 / 14.5e6, 4)
    check(wg.alpha_c, expected_alpha(freq.f, A, B, wall_rs, wall_rs))


def test_array_resistivity():
    freq = band()
    rho = np.linspace(1, 4, 8) * RHO_CU
    wg = RectangularWaveguide(freq, a=A, b=B, rho=rho)
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f, rho), rs(freq.f, rho)))


@pytest.mark.parametrize("rho", [0, None])
def test_perfect_conductor_is_lossless(rho):
    wg = RectangularWaveguide(band(), a=A, b=B, rho=rho)
    np.testing.assert_allclose(wg.alpha_c, 0, atol=1e-12)


def test_dielectric_filling():
    freq = band()
    wg = RectangularWaveguide(freq, a=A, b=B, ep_r=2.2, mu_r=1.5)
    # fc = 59.014/sqrt(3.3) = 32.487 GHz, eta = 376.73*sqrt(1.5/2.2) = 311.06 ohm
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f), rs(freq.f),
                                     ep_r=2.2, mu_r=1.5))


def test_dielectric_dict():
    freq = band()
    wg = RectangularWaveguide(freq, a=A, b=B, dielectric={"ep_r": 2.2, "mu_r": 1.5})
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f), rs(freq.f),
                                     ep_r=2.2, mu_r=1.5))


def test_zero_below_cutoff():
    # fc = 59.01 GHz, the whole band is below it
    wg = RectangularWaveguide(band(30, 55, 6), a=A, b=B)
    np.testing.assert_allclose(wg.alpha_c, 0, atol=1e-12)


def test_band_straddling_cutoff():
    freq = band(40, 90, 6)  # 40, 50 below; 60, 70, 80, 90 above 59.01 GHz
    alpha = RectangularWaveguide(freq, a=A, b=B).alpha_c
    np.testing.assert_allclose(alpha[:2], 0, atol=1e-12)
    f = freq.f[2:]
    check(alpha[2:], expected_alpha(f, A, B, rs(f), rs(f)))


def test_roughness_argument_matches_wall_roughness():
    freq = band()
    wall = {"sigma": 58e6, "rms_roughness": 1e-6}
    by_argument = RectangularWaveguide(freq, a=A, b=B, roughness=1e-6)
    by_wall = RectangularWaveguide(freq, a=A, b=B, wall_a=wall, wall_b=wall)
    check(by_argument.alpha_c, by_wall.alpha_c)


def test_wall_roughness_takes_precedence():
    freq = band()
    wall = {"sigma": 58e6, "rms_roughness": 0}
    wg = RectangularWaveguide(freq, a=A, b=B, roughness=1e-6, wall_a=wall, wall_b=wall)
    check(wg.alpha_c, expected_alpha(freq.f, A, B, rs(freq.f), rs(freq.f)))


# LOOKS WRONG: the `alpha_c` formula is said to hold for TE_0n with the mode entering only through f_c, but I would expect a and b (and Rs_a and Rs_b) to swap, giving (Rs_b + (2a/b)(f_c/f)^2 Rs_a)/(eta a sqrt(1-(f_c/f)^2)), because TE_0n is TE_n0 of the guide turned by 90 degrees; the TE01 tests assert the swapped form.
# NOT SETTLED: `alpha_c` with a complex (lossy) filling: should eta and f_c use the complex ep_r and mu_r, their real parts or their magnitudes, and is the result real?
