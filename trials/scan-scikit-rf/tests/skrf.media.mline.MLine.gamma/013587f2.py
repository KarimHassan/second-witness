import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.mline import MLine

C0 = 299792458.0  # speed of light in vacuum, m/s


def make_freq():
    return Frequency(1, 10, 10, unit="GHz")


def make_line(**kwargs):
    params = dict(
        frequency=make_freq(),
        w=3e-3,
        h=1.6e-3,
        t=None,
        ep_r=4.5,
        tand=0,
        rho=1e-30,  # practically perfect conductor
        rough=0.15e-6,
        diel="frequencyinvariant",
    )
    params.update(kwargs)
    return MLine(**params)


def test_gamma_is_finite_complex_array_over_frequency():
    gamma = make_line(tand=0.02, rho=1.68e-8, t=35e-6).gamma
    assert isinstance(gamma, np.ndarray)
    assert gamma.shape == (10,)
    assert np.iscomplexobj(gamma)
    assert np.all(np.isfinite(gamma))


@pytest.mark.parametrize("model", ["hammerstadjensen", "schneider", "wheeler"])
def test_gamma_air_substrate_phase_constant_for_quasi_static_models(model):
    gamma = make_line(ep_r=1.0, model=model).gamma
    # A homogeneous air line has ep_reff = 1, so beta = 2*pi*f/c0
    # 1 GHz: 2*pi*1e9/299792458 = 20.958450 rad/m
    # 10 GHz: 209.584502 rad/m
    f = np.arange(1, 11) * 1e9
    np.testing.assert_allclose(gamma.imag, 2 * np.pi * f / C0, rtol=1e-6)
    assert gamma.imag[0] == pytest.approx(20.958450, rel=1e-6)
    assert gamma.imag[-1] == pytest.approx(209.584502, rel=1e-6)


@pytest.mark.parametrize(
    "disp",
    ["hammerstadjensen", "kirschningjansen", "schneider", "yamashita", "none"],
)
def test_gamma_air_substrate_has_no_dispersion(disp):
    gamma = make_line(ep_r=1.0, disp=disp).gamma
    # ep_reff = ep_r = 1 at all frequencies: beta = 20.958450 rad/m per GHz
    expected = 20.958450 * np.arange(1, 11)
    np.testing.assert_allclose(gamma.imag, expected, rtol=1e-6)


@pytest.mark.parametrize("model", ["hammerstadjensen", "schneider", "wheeler"])
def test_gamma_phase_constant_between_air_and_bulk_dielectric(model):
    gamma = make_line(model=model).gamma
    # Quasi-TEM: 1 < ep_reff < ep_r, so k0 < beta < k0*sqrt(4.5)
    # k0 = 20.958450 rad/m per GHz
    k0 = 20.958450 * np.arange(1, 11)
    assert np.all(gamma.imag > k0)
    assert np.all(gamma.imag < k0 * np.sqrt(4.5))


def test_gamma_without_dispersion_phase_is_linear_in_frequency():
    beta = make_line(disp="none").gamma.imag
    # constant ep_reff: beta(n GHz) = n * beta(1 GHz)
    np.testing.assert_allclose(beta, beta[0] * np.arange(1, 11), rtol=1e-9)


def test_gamma_kirschning_jansen_effective_permittivity_rises_with_frequency():
    beta = make_line(disp="kirschningjansen").gamma.imag
    f = np.arange(1, 11) * 1e9
    ep_eff = (beta * C0 / (2 * np.pi * f)) ** 2
    assert np.all(np.diff(ep_eff) > 0)
    assert np.all(ep_eff < 4.5)


def test_gamma_lossless_line_has_negligible_attenuation():
    gamma = make_line(tand=0).gamma
    # no dielectric loss and practically no resistivity: alpha = 0 Np/m
    np.testing.assert_allclose(gamma.real, 0.0, atol=1e-6)


def test_gamma_dielectric_loss_gives_positive_increasing_attenuation():
    low = make_line(tand=0.01).gamma.real
    high = make_line(tand=0.02).gamma.real
    assert np.all(low > 0)
    assert np.all(high > low)
    assert np.all(np.diff(low) > 0)


def test_gamma_conductor_loss_follows_skin_effect_in_resistivity():
    a1 = make_line(t=35e-6, rho=1.7e-8, rough=0).gamma.real
    a4 = make_line(t=35e-6, rho=6.8e-8, rough=0).gamma.real
    assert np.all(a1 > 0)
    # surface resistance = sqrt(pi*f*mu*rho): sqrt(6.8e-8/1.7e-8) = 2
    np.testing.assert_allclose(a4 / a1, 2.0, rtol=1e-6)


def test_gamma_roughness_increases_attenuation():
    smooth = make_line(t=35e-6, rho=1.7e-8, rough=0).gamma.real
    rough = make_line(t=35e-6, rho=1.7e-8, rough=1e-6).gamma.real
    assert np.all(rough > smooth)


def test_gamma_does_not_depend_on_port_impedance():
    raw = make_line(tand=0.02).gamma
    renormalized = make_line(tand=0.02, z0_port=50).gamma
    np.testing.assert_allclose(renormalized, raw, rtol=1e-12)


# LOOKS WRONG: rho is "resistivity of conductor, ohm / m", expected ohm * m, because that is the unit of resistivity and matches the default 1.68e-8 for copper.
# LOOKS WRONG: defaults w=3 and h=1.6 with both documented "in m", expected 3e-3 and 1.6e-3, because these look like millimetre values.
# LOOKS WRONG: the Note says "QUCS mode is the default", expected the default to be neither mode or the text to define None as QUCS, because the signature gives compatibility_mode=None and only 'qucs' is described as enabling QUCS behaviour.
# LOOKS WRONG: the Kirschning reference gives Electronics Letters "vol. 8", expected vol. 18, because the 1982 volume of that journal is 18.
# NOT SETTLED: whether mu_r changes the phase constant or only the conductor loss; should beta scale with sqrt(mu_r)?
# NOT SETTLED: whether t=None only skips the width correction or also drops conductor loss; what should gamma.real include when t is None and rho > 0?
