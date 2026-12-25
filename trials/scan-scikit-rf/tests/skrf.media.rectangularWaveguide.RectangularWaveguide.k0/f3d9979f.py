import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

C0 = 299792458.0  # speed of light in vacuum, m/s (exact), = 1/sqrt(eps0*mu0)
RTOL = 1e-8  # allows for different CODATA revisions of eps0 and mu0


def make_freq():
    # 75, 80, ..., 110 GHz
    return Frequency(75, 110, 8, unit="GHz")


def f_hz():
    return np.linspace(75e9, 110e9, 8)


def vacuum_k0(f):
    # k0 = omega*sqrt(eps0*mu0) = 2*pi*f/c
    return 2 * np.pi * np.asarray(f) / C0


def test_vacuum_single_frequency_value():
    wg = RectangularWaveguide(Frequency(10, 10, 1, unit="GHz"), a=22.86e-3)
    # 2*pi*10e9/299792458 = 209.5845022 rad/m
    np.testing.assert_allclose(wg.k0, 209.5845022, rtol=1e-8)


def test_vacuum_over_band():
    wg = RectangularWaveguide(make_freq(), a=2.54e-3)
    # 2*pi*f/c: 75 GHz -> 1571.88 rad/m, 110 GHz -> 2305.43 rad/m
    np.testing.assert_allclose(wg.k0, vacuum_k0(f_hz()), rtol=RTOL)


def test_one_value_per_frequency_point():
    wg = RectangularWaveguide(make_freq(), a=2.54e-3)
    assert np.shape(wg.k0) == (8,)


@pytest.mark.parametrize(
    "ep_r, mu_r, index",
    [
        (4.0, 1.0, 2.0),  # sqrt(4*1) = 2
        (1.0, 4.0, 2.0),  # sqrt(1*4) = 2
        (2.25, 1.0, 1.5),  # sqrt(2.25*1) = 1.5
        (2.25, 4.0, 3.0),  # sqrt(2.25*4) = 3
    ],
)
def test_lossless_filling_scales_by_sqrt_ep_mu(ep_r, mu_r, index):
    wg = RectangularWaveguide(make_freq(), a=2.54e-3, ep_r=ep_r, mu_r=mu_r)
    # k0 = index * 2*pi*f/c
    np.testing.assert_allclose(wg.k0, index * vacuum_k0(f_hz()), rtol=RTOL)


def test_lossy_permittivity():
    ep_r = 2.1 - 0.05j
    wg = RectangularWaveguide(make_freq(), a=2.54e-3, ep_r=ep_r)
    # k0 = 2*pi*f/c * sqrt(2.1-0.05j), sqrt ~ 1.44924 - 0.01725j
    expected = vacuum_k0(f_hz()) * np.sqrt(ep_r)
    np.testing.assert_allclose(wg.k0, expected, rtol=RTOL)
    assert np.all(np.real(wg.k0) > 0)
    assert np.all(np.imag(wg.k0) < 0)


def test_lossy_permittivity_and_permeability():
    ep_r = 3.0 - 0.3j
    mu_r = 1.5 - 0.1j
    wg = RectangularWaveguide(make_freq(), a=2.54e-3, ep_r=ep_r, mu_r=mu_r)
    # k0**2 = (2*pi*f/c)**2 * (3-0.3j)*(1.5-0.1j) = (2*pi*f/c)**2 * (4.47-0.75j)
    np.testing.assert_allclose(
        wg.k0**2, vacuum_k0(f_hz()) ** 2 * (4.47 - 0.75j), rtol=RTOL
    )
    assert np.all(np.real(wg.k0) > 0)


def test_frequency_dependent_permittivity():
    ep_r = np.linspace(2.0, 3.0, 8)
    wg = RectangularWaveguide(make_freq(), a=2.54e-3, ep_r=ep_r)
    # k0[i] = 2*pi*f[i]/c * sqrt(ep_r[i])
    np.testing.assert_allclose(wg.k0, vacuum_k0(f_hz()) * np.sqrt(ep_r), rtol=RTOL)


def test_frequency_dependent_permeability():
    mu_r = np.linspace(1.0, 2.0, 8)
    wg = RectangularWaveguide(make_freq(), a=2.54e-3, mu_r=mu_r)
    # k0[i] = 2*pi*f[i]/c * sqrt(mu_r[i])
    np.testing.assert_allclose(wg.k0, vacuum_k0(f_hz()) * np.sqrt(mu_r), rtol=RTOL)


def test_dielectric_dict_describes_filling():
    wg = RectangularWaveguide(
        make_freq(), a=2.54e-3, dielectric={"ep_r": 2.25, "mu_r": 4.0}
    )
    # sqrt(2.25*4) = 3
    np.testing.assert_allclose(wg.k0, 3 * vacuum_k0(f_hz()), rtol=RTOL)


def test_dielectric_dict_missing_keys_default_to_one():
    only_ep = RectangularWaveguide(make_freq(), a=2.54e-3, dielectric={"ep_r": 4.0})
    only_mu = RectangularWaveguide(make_freq(), a=2.54e-3, dielectric={"mu_r": 9.0})
    empty = RectangularWaveguide(make_freq(), a=2.54e-3, dielectric={})
    # sqrt(4*1) = 2, sqrt(1*9) = 3, sqrt(1*1) = 1
    np.testing.assert_allclose(only_ep.k0, 2 * vacuum_k0(f_hz()), rtol=RTOL)
    np.testing.assert_allclose(only_mu.k0, 3 * vacuum_k0(f_hz()), rtol=RTOL)
    np.testing.assert_allclose(empty.k0, vacuum_k0(f_hz()), rtol=RTOL)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a": 2.54e-3},
        {"a": 5e-3, "b": 1e-3},
        {"a": 2.54e-3, "m": 2, "n": 0},
        {"a": 2.54e-3, "m": 1, "n": 1, "mode_type": "tm", "model": "marcuvitz"},
        {"a": 2.54e-3, "rho": None},
        {"a": 2.54e-3, "rho": 1e-6, "roughness": 1e-6},
        {"a": 2.54e-3, "z0_port": 50},
    ],
)
def test_independent_of_geometry_mode_walls_and_port(kwargs):
    wg = RectangularWaveguide(make_freq(), ep_r=4.0, **kwargs)
    # k0 = omega*sqrt(eps*mu) depends only on frequency and filling: 2*2*pi*f/c
    np.testing.assert_allclose(wg.k0, 2 * vacuum_k0(f_hz()), rtol=RTOL)


def test_below_cutoff_is_still_the_filling_wave_number():
    # TE10 cutoff for a = 22.86 mm: c/(2a) = 6.557 GHz, so 5 GHz is below it
    wg = RectangularWaveguide(Frequency(5, 5, 1, unit="GHz"), a=22.86e-3)
    # 2*pi*5e9/299792458 = 104.7922511 rad/m
    np.testing.assert_allclose(wg.k0, 104.7922511, rtol=1e-8)


def test_consistent_with_ep_and_mu_properties():
    wg = RectangularWaveguide(make_freq(), a=2.54e-3, ep_r=2.5 - 0.01j, mu_r=1.2)
    # k0 = omega*sqrt(ep*mu)
    expected = 2 * np.pi * f_hz() * np.sqrt(wg.ep * wg.mu)
    np.testing.assert_allclose(wg.k0, expected, rtol=1e-12)
