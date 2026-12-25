import warnings

import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

C0 = 299792458.0  # speed of light in vacuum, m/s
A = 2.54e-3       # WR-10 width, 100 mil = 100 * 25.4e-6 m
B = 1.27e-3       # a / 2


def make_freq():
    return Frequency(75, 110, 8, unit="GHz")


def expected_lambda(f, a=A, b=B, m=1, n=0, ep_r=1.0, mu_r=1.0):
    # k = 2*pi*f*sqrt(ep_r*mu_r)/c0
    # kc = sqrt((m*pi/a)^2 + (n*pi/b)^2)
    # beta = sqrt(k^2 - kc^2), lambda_g = 2*pi/beta
    k = 2 * np.pi * f * np.sqrt(ep_r * mu_r) / C0
    kc = np.sqrt((m * np.pi / a) ** 2 + (n * np.pi / b) ** 2)
    return 2 * np.pi / np.sqrt(k**2 - kc**2)


@pytest.mark.parametrize("rho", [0, None])
def test_te10_perfect_walls(rho):
    freq = make_freq()
    wg = RectangularWaveguide(freq, a=A, b=B, rho=rho)
    # 2*pi/sqrt((2*pi*f/c0)^2 - (pi/2.54e-3)^2)
    np.testing.assert_allclose(wg.lambda_guide, expected_lambda(freq.f), rtol=1e-7)


def test_te10_single_point_hand_value():
    freq = Frequency(100, 100, 1, unit="GHz")
    wg = RectangularWaveguide(freq, a=A, b=B, rho=0)
    # lambda0 = c0/100e9 = 2.99792458 mm; lambda_c = 2a = 5.08 mm
    # lambda0/lambda_c = 0.5901426; squared = 0.3482683
    # sqrt(1 - 0.3482683) = 0.8072990
    # lambda_g = 2.99792458 / 0.8072990 = 3.713525 mm
    np.testing.assert_allclose(wg.lambda_guide, [3.713525e-3], rtol=1e-5)


def test_default_height_is_half_width():
    freq = Frequency(130, 170, 5, unit="GHz")
    wg = RectangularWaveguide(freq, a=A, m=1, n=1, mode_type="tm", rho=0)
    # b = a/2, kc = sqrt((pi/a)^2 + (pi/(a/2))^2), f_c = 132 GHz
    above = Frequency(140, 170, 4, unit="GHz")
    wg = RectangularWaveguide(above, a=A, m=1, n=1, mode_type="tm", rho=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = wg.lambda_guide
    np.testing.assert_allclose(result, expected_lambda(above.f, m=1, n=1), rtol=1e-7)


@pytest.mark.parametrize(
    "mode_type,m,n,start,stop",
    [
        ("te", 2, 0, 130, 170),  # f_c = c0/a = 118.0 GHz
        ("te", 0, 1, 130, 170),  # f_c = c0/(2b) = 118.0 GHz
        ("te", 1, 1, 140, 180),  # f_c = 132.0 GHz
        ("tm", 2, 1, 180, 220),  # f_c = 166.9 GHz
    ],
)
def test_higher_modes_perfect_walls(mode_type, m, n, start, stop):
    freq = Frequency(start, stop, 5, unit="GHz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wg = RectangularWaveguide(freq, a=A, b=B, mode_type=mode_type, m=m, n=n, rho=0)
        result = wg.lambda_guide
    # 2*pi/sqrt(k^2 - (m*pi/a)^2 - (n*pi/b)^2)
    np.testing.assert_allclose(result, expected_lambda(freq.f, m=m, n=n), rtol=1e-7)


def test_filling_material():
    freq = make_freq()
    wg = RectangularWaveguide(freq, a=A, b=B, ep_r=2.2, mu_r=1.5, rho=0)
    # k = 2*pi*f*sqrt(2.2*1.5)/c0
    np.testing.assert_allclose(
        wg.lambda_guide, expected_lambda(freq.f, ep_r=2.2, mu_r=1.5), rtol=1e-7
    )


def test_dielectric_dict():
    freq = make_freq()
    wg = RectangularWaveguide(freq, a=A, b=B, dielectric={"ep_r": 2.2}, rho=0)
    # k = 2*pi*f*sqrt(2.2)/c0
    np.testing.assert_allclose(
        wg.lambda_guide, expected_lambda(freq.f, ep_r=2.2), rtol=1e-7
    )


def test_frequency_dependent_permittivity():
    freq = make_freq()
    ep_r = np.linspace(1.0, 3.0, 8)
    wg = RectangularWaveguide(freq, a=A, b=B, ep_r=ep_r, rho=0)
    # same formula evaluated point by point with ep_r[i]
    np.testing.assert_allclose(
        wg.lambda_guide, expected_lambda(freq.f, ep_r=ep_r), rtol=1e-7
    )


def test_lossy_dielectric_uses_phase_constant():
    freq = make_freq()
    ep_r = 2.0 - 0.2j
    wg = RectangularWaveguide(freq, a=A, b=B, ep_r=ep_r, rho=0)
    # gamma = sqrt(kc^2 - k^2), beta = |Im(gamma)|, lambda_g = 2*pi/beta
    k2 = (2 * np.pi * freq.f / C0) ** 2 * ep_r
    beta = np.abs(np.sqrt((np.pi / A) ** 2 - k2).imag)
    np.testing.assert_allclose(wg.lambda_guide, 2 * np.pi / beta, rtol=1e-7)


def test_marcuvitz_walls_leave_wavelength_lossless():
    freq = make_freq()
    wg = RectangularWaveguide(freq, a=A, b=B, rho=1e-6, model="marcuvitz")
    # phase constant stays lossless, so lambda_g is the perfect-wall value
    np.testing.assert_allclose(wg.lambda_guide, expected_lambda(freq.f), rtol=1e-7)


@pytest.mark.parametrize("mode_type,m,n", [("te", 1, 1), ("tm", 1, 1)])
def test_lomakin_fallback_modes_have_lossless_wavelength(mode_type, m, n):
    freq = Frequency(140, 180, 5, unit="GHz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wg = RectangularWaveguide(freq, a=A, b=B, mode_type=mode_type, m=m, n=n)
        result = wg.lambda_guide
    # follows marcuvitz: 2*pi/sqrt(k^2 - (pi/a)^2 - (pi/b)^2)
    np.testing.assert_allclose(result, expected_lambda(freq.f, m=m, n=n), rtol=1e-7)


def test_lomakin_lossy_walls_shape_wavelength():
    freq = make_freq()
    result = RectangularWaveguide(freq, a=A, b=B).lambda_guide
    lossless = expected_lambda(freq.f)
    # the wall loss changes beta, by a small amount for copper
    assert not np.allclose(result, lossless, rtol=1e-7, atol=0)
    np.testing.assert_allclose(result, lossless, rtol=1e-2)


@pytest.mark.parametrize("model", ["lomakin", "marcuvitz"])
def test_is_two_pi_over_beta(model):
    freq = make_freq()
    wg = RectangularWaveguide(freq, a=A, b=B, rho=1e-7, roughness=0.3e-6, model=model)
    # lambda_g = 2*pi/beta with beta = Im(gamma)
    np.testing.assert_allclose(wg.lambda_guide, 2 * np.pi / wg.gamma.imag, rtol=1e-12)


def test_result_is_real_positive_per_frequency():
    freq = make_freq()
    result = np.asarray(RectangularWaveguide(freq, a=A, b=B).lambda_guide)
    assert result.shape == (8,)  # one value for each of the 8 points
    assert np.isrealobj(result)
    assert np.all(result > 0)
