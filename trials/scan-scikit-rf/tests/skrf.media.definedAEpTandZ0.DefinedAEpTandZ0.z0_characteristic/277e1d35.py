import warnings

import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.definedAEpTandZ0 import DefinedAEpTandZ0

C0 = 299792458.0  # speed of light in vacuum, m/s
DB_PER_NP = 20.0 / np.log(10.0)  # 8.685889638 dB = 1 Np


def make_freq():
    # 1, 2, ..., 10 GHz
    return Frequency(1, 10, 10, unit="ghz")


def expected_z0(f, zn, ep_r, alpha_c=0.0, alpha_d=0.0):
    """Documented RLGC model, with alpha_c and alpha_d in Np/m."""
    w = 2 * np.pi * f
    r = 2 * zn * alpha_c  # R = 2 Zn alpha_conductor
    ind = zn * np.sqrt(ep_r) / C0  # L = Zn sqrt(ep_r) / c0
    g = 2 / zn * alpha_d  # G = 2 alpha_dielectric / Zn
    cap = np.sqrt(ep_r) / (C0 * zn)  # C = sqrt(ep_r) / (c0 Zn)
    return np.sqrt((r + 1j * w * ind) / (g + 1j * w * cap))


@pytest.mark.parametrize("zn", [25.0, 50.0, 93.0])
@pytest.mark.parametrize("ep_r", [1.0, 2.2, 9.8])
def test_lossless_line_returns_nominal_impedance(zn, ep_r):
    media = DefinedAEpTandZ0(make_freq(), ep_r=ep_r, z0=zn)
    # R = G = 0, so Z0 = sqrt(L/C) = sqrt(Zn^2) = Zn
    np.testing.assert_allclose(media.z0_characteristic, zn * np.ones(10), rtol=1e-12)


def test_default_impedance_is_50_ohm():
    media = DefinedAEpTandZ0(make_freq())
    # default z0 = 50, no losses, so Z0 = 50
    np.testing.assert_allclose(media.z0_characteristic, 50 * np.ones(10), rtol=1e-12)


def test_conductor_loss_single_point_numeric_value():
    freq = Frequency(1, 1, 1, unit="ghz")
    media = DefinedAEpTandZ0(freq, A=100.0, f_A=1e9, ep_r=4.0, z0=50.0)
    # alpha = 100 dB/m / 8.685889638 = 11.512925 Np/m
    # R = 2 * 50 * 11.512925 = 1151.2925 ohm/m
    # wL = 2 pi 1e9 * 50 * 2 / 299792458 = 2095.845 ohm/m
    # Z0 = 50 sqrt(1 - j R/(wL)) = 50 sqrt(1 - 0.549321j)
    #    = 50 (1.034636 - 0.265466j) = 51.732 - 13.273j
    np.testing.assert_allclose(
        media.z0_characteristic, np.array([51.732 - 13.273j]), rtol=1e-4
    )


@pytest.mark.parametrize("f_a", [1.0, 1e9, 5e9])
def test_conductor_loss_follows_sqrt_frequency_scaling(f_a):
    freq = make_freq()
    a_db = 3.0 * np.sqrt(f_a / 1e9)
    media = DefinedAEpTandZ0(freq, A=a_db, f_A=f_a, ep_r=3.0, z0=75.0)
    # alpha(f) = A sqrt(f / f_A) / 8.685889638 Np/m
    alpha_c = a_db * np.sqrt(freq.f / f_a) / DB_PER_NP
    expected = expected_z0(freq.f, 75.0, 3.0, alpha_c=alpha_c)
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-8)


def test_conductor_loss_gives_capacitive_reactance_that_decays_with_frequency():
    media = DefinedAEpTandZ0(make_freq(), A=10.0, f_A=1e9, ep_r=3.0, z0=50.0)
    z = media.z0_characteristic
    # Z0 = Zn sqrt(1 - j R/(wL)), R/(wL) ~ 1/sqrt(f)
    assert np.all(z.imag < 0)
    assert np.all(z.real > 50.0)
    assert np.all(np.diff(np.abs(z - 50.0)) < 0)


def test_dielectric_loss_enters_through_shunt_conductance():
    freq = make_freq()
    media = DefinedAEpTandZ0(freq, ep_r=4.0, tanD=0.05, z0=50.0)
    alpha_d = media.alpha_dielectric
    # R = 0, G = 2 alpha_dielectric / 50, L and C from ep_r = 4
    expected = expected_z0(freq.f, 50.0, 4.0, alpha_d=alpha_d)
    z = media.z0_characteristic
    np.testing.assert_allclose(z, expected, rtol=1e-8)
    # G > 0 makes the angle of jwL / (G + jwC) positive
    assert np.all(z.imag > 0)


def test_conductor_and_dielectric_loss_combined():
    freq = make_freq()
    media = DefinedAEpTandZ0(freq, A=5.0, f_A=1e9, ep_r=2.5, tanD=0.02, z0=60.0)
    # alpha_c = 5 sqrt(f / 1e9) / 8.685889638 Np/m
    alpha_c = 5.0 * np.sqrt(freq.f / 1e9) / DB_PER_NP
    expected = expected_z0(
        freq.f, 60.0, 2.5, alpha_c=alpha_c, alpha_d=media.alpha_dielectric
    )
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-8)


def test_djordjevic_model_without_dielectric_loss():
    freq = make_freq()
    media = DefinedAEpTandZ0(
        freq, A=5.0, f_A=1e9, ep_r=3.0, tanD=0.0, z0=50.0,
        model="djordjevicsvensson",
    )
    # tanD = 0 means no dispersion (m = 0), so ep_r(f) = 3 and G = 0
    alpha_c = 5.0 * np.sqrt(freq.f / 1e9) / DB_PER_NP
    expected = expected_z0(freq.f, 50.0, 3.0, alpha_c=alpha_c)
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-8)


@pytest.mark.parametrize(
    "zn",
    [np.linspace(40.0, 60.0, 10), np.linspace(40.0, 60.0, 10) - 2j],
)
def test_array_impedance_is_returned_unmodified(zn):
    media = DefinedAEpTandZ0(
        make_freq(), A=5.0, f_A=1e9, ep_r=3.0, tanD=0.02, z0=zn.copy()
    )
    # array-like z0 is assigned to Z0 without applying the RLGC model
    np.testing.assert_allclose(media.z0_characteristic, zn, rtol=1e-12)


def test_port_impedance_does_not_change_characteristic_impedance():
    freq = make_freq()
    media = DefinedAEpTandZ0(freq, A=5.0, f_A=1e9, ep_r=3.0, z0=50.0, z0_port=75.0)
    # z0_port only renormalizes generated networks
    alpha_c = 5.0 * np.sqrt(freq.f / 1e9) / DB_PER_NP
    expected = expected_z0(freq.f, 50.0, 3.0, alpha_c=alpha_c)
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-8)


def test_deprecated_Z0_only_warns():
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with pytest.warns((DeprecationWarning, FutureWarning)):
            media = DefinedAEpTandZ0(make_freq(), z0=50.0, Z0=75.0)
    # Z0 is documented to only emit a warning, so z0 = 50 still applies
    np.testing.assert_allclose(media.z0_characteristic, 50 * np.ones(10), rtol=1e-12)


# LOOKS WRONG: eps_r(f) = eps_inf + m ln((f_high + j f_eps)/(f_low + j f_eps)), I would expect j f in place of j f_eps, because as written the right side does not depend on f.
# LOOKS WRONG: eps_r = eps' + j eps' tand, I would expect eps' - j eps' tand, because with the exp(+jwt) convention of R + jwL a passive dielectric has a negative imaginary part.
# LOOKS WRONG: the examples pass tand=0.02 and f_Ep=1e9, I would expect tanD and f_ep, because the signature uses those names and the other spellings can be silently absorbed by **kwargs.
# LOOKS WRONG: A is in dB/m/sqrt(Hz) with A(f) = A sqrt(f/f_A), I would expect A in dB/m (the value at f_A), because f/f_A is dimensionless.

# NOT SETTLED: with djordjevicsvensson and tanD > 0, should eps_r in L and C be the input ep_r, the real part of eps_r(f), or the complex eps_r(f)?
