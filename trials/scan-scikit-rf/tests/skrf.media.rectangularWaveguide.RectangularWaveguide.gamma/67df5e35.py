import warnings

import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

A = 2.54e-3  # 100 mil
B = 1.27e-3
NP2DB = 20 * np.log10(np.e)


def band():
    return Frequency(75, 110, 8, unit="GHz")


def expected_lossless(f, a, b, m, n, ep_r=1, mu_r=1):
    # gamma = sqrt(kc^2 - k0^2)
    # kc^2 = (m*pi/a)^2 + (n*pi/b)^2
    # k0^2 = (2*pi*f)^2 * mu_0*mu_r * epsilon_0*ep_r
    kc2 = (m * np.pi / a) ** 2 + (n * np.pi / b) ** 2
    k02 = (2 * np.pi * f) ** 2 * mu_0 * mu_r * epsilon_0 * ep_r
    return np.sqrt(kc2 - k02 + 0j)


def make(**kw):
    kw.setdefault("a", A)
    kw.setdefault("b", B)
    return RectangularWaveguide(band(), **kw)


@pytest.mark.parametrize("rho", [None, 0])
def test_lossless_te10_above_cutoff(rho):
    freq = band()
    g = RectangularWaveguide(freq, a=A, b=B, rho=rho).gamma
    # j*sqrt((2*pi*f/c)^2 - (pi/2.54e-3)^2)
    np.testing.assert_allclose(g, expected_lossless(freq.f, A, B, 1, 0), rtol=1e-9)
    assert np.all(g.imag > 0)
    np.testing.assert_allclose(g.real, 0, atol=1e-9)


def test_lossless_single_value_at_100_ghz():
    freq = Frequency(100, 100, 1, unit="GHz")
    g = RectangularWaveguide(freq, a=A, rho=None).gamma
    # k0 = 2*pi*1e11/299792458 = 2095.845 rad/m
    # kc = pi/2.54e-3 = 1236.848 rad/m
    # beta = sqrt(2095.845^2 - 1236.848^2) = 1691.97 rad/m
    assert g[0].imag == pytest.approx(1691.97, rel=1e-4)
    assert g[0].real == pytest.approx(0, abs=1e-9)


def test_lossless_below_cutoff_is_real_and_positive():
    # fc = c/(2a) = 299792458/(2*2.54e-3) = 59.01 GHz
    freq = Frequency(30, 50, 3, unit="GHz")
    g = RectangularWaveguide(freq, a=A, rho=None).gamma
    np.testing.assert_allclose(g, expected_lossless(freq.f, A, B, 1, 0), rtol=1e-9)
    assert np.all(g.real > 0)
    np.testing.assert_allclose(g.imag, 0, atol=1e-9)


@pytest.mark.parametrize(
    "mode_type,m,n",
    [("te", 2, 0), ("te", 0, 1), ("te", 1, 1), ("tm", 1, 1), ("tm", 2, 1)],
)
def test_lossless_higher_modes(mode_type, m, n):
    freq = band()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = RectangularWaveguide(
            freq, a=A, b=B, mode_type=mode_type, m=m, n=n, rho=None
        ).gamma
    # sqrt((m*pi/a)^2 + (n*pi/b)^2 - k0^2)
    np.testing.assert_allclose(g, expected_lossless(freq.f, A, B, m, n), rtol=1e-9)


def test_lossless_filled_guide():
    freq = band()
    g = make(rho=None, ep_r=2.2, mu_r=1.5).gamma
    # k0^2 is multiplied by ep_r*mu_r = 2.2*1.5 = 3.3
    np.testing.assert_allclose(
        g, expected_lossless(freq.f, A, B, 1, 0, 2.2, 1.5), rtol=1e-9
    )


def test_lossy_filling():
    freq = band()
    ep_r = 2.2 - 0.02j
    g = make(rho=None, ep_r=ep_r).gamma
    # sqrt((pi/a)^2 - (2*pi*f/c)^2 * (2.2 - 0.02j))
    np.testing.assert_allclose(
        g, expected_lossless(freq.f, A, B, 1, 0, ep_r), rtol=1e-9
    )
    assert np.all(g.real > 0)
    assert np.all(g.imag > 0)


def test_dielectric_dict_matches_formula():
    freq = band()
    g = make(rho=None, dielectric={"ep_r": 2.1 - 0.01j, "mu_r": 1.2}).gamma
    # k0^2 is multiplied by (2.1 - 0.01j)*1.2
    np.testing.assert_allclose(
        g, expected_lossless(freq.f, A, B, 1, 0, 2.1 - 0.01j, 1.2), rtol=1e-9
    )


def test_default_height_is_half_width():
    g_default = RectangularWaveguide(band(), a=A).gamma
    g_explicit = make().gamma
    # b = a/2 = 1.27e-3
    np.testing.assert_allclose(g_default, g_explicit, rtol=1e-12)


@pytest.mark.parametrize("model", ["lomakin", "marcuvitz"])
def test_lossy_walls_attenuate(model):
    g = make(model=model).gamma
    assert g.shape == (8,)
    assert np.all(g.real > 0)
    assert np.all(g.imag > 0)


def test_marcuvitz_keeps_lossless_phase():
    freq = band()
    g = make(model="marcuvitz").gamma
    # imag part = beta of the lossless guide
    np.testing.assert_allclose(
        g.imag, expected_lossless(freq.f, A, B, 1, 0).imag, rtol=1e-9
    )


def test_marcuvitz_attenuation_is_power_loss_alpha():
    guide = make(model="marcuvitz")
    # real part = alpha_c, the power loss method attenuation in Np/m
    np.testing.assert_allclose(guide.gamma.real, guide.alpha_c, rtol=1e-9)


def test_marcuvitz_attenuation_scales_with_surface_resistance():
    g1 = make(model="marcuvitz", rho=1e-8).gamma
    g4 = make(model="marcuvitz", rho=4e-8).gamma
    # skin effect: Rs is proportional to sqrt(rho), sqrt(4e-8/1e-8) = 2
    np.testing.assert_allclose(g4.real, 2 * g1.real, rtol=1e-4)


def test_lomakin_shapes_phase_constant():
    freq = band()
    g = make(rho=1e-6).gamma
    beta0 = expected_lossless(freq.f, A, B, 1, 0).imag
    # wall loss changes beta away from the lossless value
    assert np.all(np.abs(g.imag - beta0) > 1e-6 * beta0)


@pytest.mark.parametrize("mode_type,m,n", [("tm", 1, 1), ("te", 1, 1)])
def test_lomakin_falls_back_to_marcuvitz_with_warning(mode_type, m, n):
    freq = Frequency(180, 220, 5, unit="GHz")
    kw = dict(a=A, b=B, mode_type=mode_type, m=m, n=n)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        g_lom = RectangularWaveguide(freq, model="lomakin", **kw).gamma
    assert len(record) > 0
    g_mar = RectangularWaveguide(freq, model="marcuvitz", **kw).gamma
    np.testing.assert_allclose(g_lom, g_mar, rtol=1e-12)


@pytest.mark.parametrize("model", ["lomakin", "marcuvitz"])
def test_te01_equals_te10_of_rotated_guide(model):
    freq = Frequency(130, 170, 5, unit="GHz")
    wide = {"sigma": 3e7}
    narrow = {"sigma": 1e7}
    g10 = RectangularWaveguide(
        freq, a=A, b=B, m=1, n=0, wall_a=wide, wall_b=narrow, model=model
    ).gamma
    g01 = RectangularWaveguide(
        freq, a=B, b=A, m=0, n=1, wall_a=narrow, wall_b=wide, model=model
    ).gamma
    # same physical guide turned by 90 degrees
    np.testing.assert_allclose(g01, g10, rtol=1e-9)


@pytest.mark.parametrize("model", ["lomakin", "marcuvitz"])
def test_wall_dicts_equivalent_to_rho(model):
    g_rho = make(rho=1 / 58e6, model=model).gamma
    wall = {"sigma": 58e6}
    g_wall = make(wall_a=wall, wall_b=wall, model=model).gamma
    g_list = make(wall_a=[wall], wall_b=[wall], model=model).gamma
    # sigma = 1/rho = 58e6 S/m
    np.testing.assert_allclose(g_wall, g_rho, rtol=1e-9)
    np.testing.assert_allclose(g_list, g_rho, rtol=1e-9)


def test_roughness_applies_to_walls_without_own_value():
    bare = {"sigma": 58e6}
    rough = {"sigma": 58e6, "rms_roughness": 0.5e-6}
    g_global = make(wall_a=bare, wall_b=bare, roughness=0.5e-6).gamma
    g_own = make(wall_a=rough, wall_b=rough).gamma
    np.testing.assert_allclose(g_global, g_own, rtol=1e-9)


def test_own_roughness_takes_precedence():
    rough = {"sigma": 58e6, "rms_roughness": 0.2e-6}
    g1 = make(wall_a=rough, wall_b=rough).gamma
    g2 = make(wall_a=rough, wall_b=rough, roughness=2e-6).gamma
    np.testing.assert_allclose(g2, g1, rtol=1e-12)


def test_roughness_increases_attenuation():
    smooth = make().gamma
    rough = make(roughness=1e-6).gamma
    assert np.all(rough.real > smooth.real)


def test_array_rho_matches_scalar_rho():
    g_scalar = make(rho=2e-8).gamma
    g_array = make(rho=np.full(8, 2e-8)).gamma
    np.testing.assert_allclose(g_array, g_scalar, rtol=1e-12)


def test_documented_wr12_brass_loss():
    freq = Frequency(60, 90, 61, unit="GHz")
    wr12 = RectangularWaveguide(
        freq,
        a=3.0988e-3,
        b=1.5494e-3,
        wall_a={"sigma": 0.28 * 58e6, "rms_roughness": 1e-6},
        wall_b={"sigma": 0.28 * 58e6, "rms_roughness": 0.4e-6},
    )
    # documented: s21 of 100 mm at 90 GHz = -1.002 dB = -Re(gamma)*0.1*8.686
    loss_db = -NP2DB * wr12.gamma[-1].real * 0.1
    assert loss_db == pytest.approx(-1.002, abs=0.00051)


def test_documented_wr65_enig_and_copper_loss():
    enig = [
        {"sigma": 41.1e6, "rms_roughness": 50e-9, "boundary_loc": 0},
        {"sigma": 14.5e6, "mu_r": 20, "rms_roughness": 50e-9,
         "boundary_loc": 0.05e-6},
        {"sigma": 58e6, "rms_roughness": 0.2e-6, "boundary_loc": 4.05e-6},
    ]
    freq = Frequency(110, 170, 61, unit="GHz")
    wr65 = RectangularWaveguide(
        freq, a=1.6510e-3, b=0.8255e-3, wall_a=enig, wall_b=enig
    )
    copper = RectangularWaveguide(freq, a=1.6510e-3, b=0.8255e-3, rho=1 / 58e6)
    # documented: 20.3 dB/m (ENIG) and 4.6 dB/m (smooth copper) at 170 GHz
    assert NP2DB * wr65.gamma[-1].real == pytest.approx(20.3, abs=0.051)
    assert NP2DB * copper.gamma[-1].real == pytest.approx(4.6, abs=0.051)


# LOOKS WRONG: "With a lossless filling this is purely imaginary above cutoff ... purely real below", I would expect "lossless filling and lossless walls", because the same paragraph says lossy walls make it complex and the default walls are lossy copper.
# LOOKS WRONG: "longitudinal wave number" k_z = sqrt(kc^2 - k0^2), I would expect this to be called gamma = j*k_z with k_z = sqrt(k0^2 - kc^2), because the longitudinal wave number is real for a propagating lossless mode.
