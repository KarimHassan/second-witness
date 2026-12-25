import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial

C0 = 299792458.0  # speed of light in vacuum, m/s
DB_PER_NP = 20 / np.log(10)  # 8.685889638 dB per neper
FT = 0.3048  # metres per foot


def make_freq():
    return Frequency(1, 10, 11, unit="GHz")


def check_gamma(media, alpha, vf):
    f = media.frequency.f
    # beta = 2*pi*f / (VF * c)
    beta = 2 * np.pi * f / (vf * C0)
    gamma = np.asarray(media.gamma)
    assert gamma.shape == f.shape
    np.testing.assert_allclose(gamma.real, alpha * np.ones_like(f), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(gamma.imag, beta * np.ones_like(f), rtol=1e-6)


def check_z0(media, z0):
    actual = np.asarray(media.z0)
    assert actual.shape == media.frequency.f.shape
    np.testing.assert_allclose(actual, z0 * np.ones(actual.shape), rtol=1e-6, atol=1e-6)


def test_defaults_are_lossless_50_ohm_vacuum_velocity():
    media = Coaxial.from_attenuation_VF(make_freq())
    # z0 = 50, att = 0 -> alpha = 0, VF = 1 -> beta = 2*pi*f/c
    check_z0(media, 50)
    check_gamma(media, alpha=0.0, vf=1.0)


@pytest.mark.parametrize("z0", [25, 50, 75, 100])
def test_characteristic_impedance_lossless(z0):
    media = Coaxial.from_attenuation_VF(make_freq(), z0=z0, VF=0.7)
    # z0 is the requested value
    check_z0(media, z0)


@pytest.mark.parametrize("z0", [50, 75])
def test_characteristic_impedance_lossy(z0):
    media = Coaxial.from_attenuation_VF(make_freq(), z0=z0, att=2.0, VF=0.66)
    # z0 is the requested value, also with loss
    check_z0(media, z0)


@pytest.mark.parametrize("vf", [1.0, 0.85, 0.66, 0.5])
def test_velocity_factor_sets_phase_constant(vf):
    media = Coaxial.from_attenuation_VF(make_freq(), VF=vf)
    # beta = 2*pi*f/(vf*c), alpha = 0
    check_gamma(media, alpha=0.0, vf=vf)


@pytest.mark.parametrize(
    "unit, alpha",
    [
        ("dB/m", 3.0 / DB_PER_NP),  # 3/8.685889638 = 0.345388 Np/m
        ("dB/100m", 3.0 / DB_PER_NP / 100),  # 0.00345388 Np/m
        ("dB/ft", 3.0 / DB_PER_NP / FT),  # 0.345388/0.3048 = 1.133161 Np/m
        ("dB/100ft", 3.0 / DB_PER_NP / (100 * FT)),  # 0.345388/30.48 = 0.01133161 Np/m
        ("Neper/m", 3.0),  # already Np/m
        ("Np/m", 3.0),  # alias of Neper/m
        ("Neper/ft", 3.0 / FT),  # 3/0.3048 = 9.842520 Np/m
        ("Np/ft", 3.0 / FT),  # alias of Neper/ft
    ],
)
def test_attenuation_units(unit, alpha):
    media = Coaxial.from_attenuation_VF(make_freq(), att=3.0, unit=unit, VF=0.8)
    check_gamma(media, alpha=alpha, vf=0.8)


def test_default_unit_is_db_per_metre():
    media = Coaxial.from_attenuation_VF(make_freq(), att=1.5)
    # 1.5 dB/m / 8.685889638 = 0.172694 Np/m
    check_gamma(media, alpha=1.5 / DB_PER_NP, vf=1.0)


def test_attenuation_array():
    freq = make_freq()
    att = np.linspace(0.1, 2.0, len(freq.f))
    media = Coaxial.from_attenuation_VF(freq, att=att, VF=0.7)
    # alpha[i] = att[i] / 8.685889638
    check_gamma(media, alpha=att / DB_PER_NP, vf=0.7)
    check_z0(media, 50)


def test_velocity_factor_array():
    freq = make_freq()
    vf = np.linspace(0.6, 0.9, len(freq.f))
    media = Coaxial.from_attenuation_VF(freq, att=1.0, VF=vf)
    # beta[i] = 2*pi*f[i]/(vf[i]*c), alpha = 1/8.685889638
    check_gamma(media, alpha=1.0 / DB_PER_NP, vf=vf)
    check_z0(media, 50)


def test_matched_line_s_parameters():
    media = Coaxial.from_attenuation_VF(make_freq(), z0=75, att=2.0, VF=0.66)
    length = 0.5
    ntw = media.line(length, "m")
    f = media.frequency.f
    # S21 = exp(-(alpha + j*beta)*d), alpha = 2/8.685889638, beta = 2*pi*f/(0.66*c)
    s21 = np.exp(-(2.0 / DB_PER_NP + 2j * np.pi * f / (0.66 * C0)) * length)
    np.testing.assert_allclose(ntw.s[:, 1, 0], s21, rtol=1e-6)
    np.testing.assert_allclose(ntw.s[:, 0, 0], 0, atol=1e-8)
    # z0_port is None -> port impedance is the line's z0 = 75
    np.testing.assert_allclose(ntw.z0, 75, rtol=1e-6)
    # insertion loss = 2 dB/m * 0.5 m = 1 dB
    np.testing.assert_allclose(ntw.s_db[:, 1, 0], -1.0, rtol=1e-6)


def test_z0_port_renormalizes_network():
    media = Coaxial.from_attenuation_VF(make_freq(), z0_port=50, z0=75, att=1.0, VF=0.8)
    length = 0.1
    ntw = media.line(length, "m")
    f = media.frequency.f
    t = np.exp(-(1.0 / DB_PER_NP + 2j * np.pi * f / (0.8 * C0)) * length)
    g = 0.2  # (75 - 50) / (75 + 50)
    s11 = g * (1 - t**2) / (1 - g**2 * t**2)
    s21 = (1 - g**2) * t / (1 - g**2 * t**2)
    np.testing.assert_allclose(ntw.z0, 50, rtol=1e-9)
    np.testing.assert_allclose(ntw.s[:, 0, 0], s11, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(ntw.s[:, 1, 0], s21, rtol=1e-5)
    # the media's own characteristic impedance stays 75
    check_z0(media, 75)


# LOOKS WRONG: the unit list is written as 'dB/m', dB/100m'', expected 'dB/m', 'dB/100m', because the quotes around dB/100m are misplaced.
