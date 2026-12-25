import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

# Speed of light in vacuum (m/s); k0 = w*sqrt(ep*mu) = 2*pi*f*sqrt(ep_r*mu_r)/C
C = 299792458.0
RTOL = 1e-8


def make_freq():
    # 80, 90, 100, 110 GHz
    return Frequency(80, 110, 4, unit="ghz")


F_HZ = np.array([80e9, 90e9, 100e9, 110e9])


def assert_k0(media, expected):
    actual = np.asarray(media.k0)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0)


def test_k0_vacuum_default_filling():
    media = CircularWaveguide(make_freq(), r=1.195e-3)
    # 2*pi*f/299792458, e.g. 100 GHz -> about 2095.845 rad/m
    assert_k0(media, 2 * np.pi * F_HZ / C)


def test_k0_single_point_numeric_value():
    media = CircularWaveguide(Frequency(1, 1, 1, unit="ghz"), r=0.2)
    # 2*pi*1e9/299792458 = 20.958450219516818 rad/m
    assert_k0(media, [20.958450219516818])


@pytest.mark.parametrize(
    "ep_r, mu_r, factor",
    [
        (4.0, 1.0, 2.0),  # sqrt(4*1) = 2
        (1.0, 9.0, 3.0),  # sqrt(1*9) = 3
        (4.0, 9.0, 6.0),  # sqrt(4*9) = 6
        (2.25, 1.0, 1.5),  # sqrt(2.25*1) = 1.5
        (8.0, 0.5, 2.0),  # sqrt(8*0.5) = 2
    ],
)
def test_k0_scales_with_sqrt_of_material(ep_r, mu_r, factor):
    media = CircularWaveguide(make_freq(), r=1.195e-3, ep_r=ep_r, mu_r=mu_r)
    # factor * 2*pi*f/299792458
    assert_k0(media, factor * 2 * np.pi * F_HZ / C)


def test_k0_array_ep_r_is_applied_per_frequency():
    ep_r = np.array([1.0, 4.0, 9.0, 16.0])
    media = CircularWaveguide(make_freq(), r=1.195e-3, ep_r=ep_r)
    # sqrt(ep_r) = 1, 2, 3, 4
    assert_k0(media, np.array([1, 2, 3, 4]) * 2 * np.pi * F_HZ / C)


def test_k0_array_mu_r_is_applied_per_frequency():
    mu_r = np.array([16.0, 9.0, 4.0, 1.0])
    media = CircularWaveguide(make_freq(), r=1.195e-3, mu_r=mu_r)
    # sqrt(mu_r) = 4, 3, 2, 1
    assert_k0(media, np.array([4, 3, 2, 1]) * 2 * np.pi * F_HZ / C)


def test_k0_lossy_dielectric_is_complex():
    media = CircularWaveguide(make_freq(), r=1.195e-3, ep_r=3 - 4j)
    # (2 - 1j)**2 = 4 - 4j - 1 = 3 - 4j, so sqrt(3 - 4j) = 2 - 1j
    assert_k0(media, (2 - 1j) * 2 * np.pi * F_HZ / C)


def test_k0_lossy_dielectric_and_magnetic():
    media = CircularWaveguide(make_freq(), r=1.195e-3, ep_r=3 - 4j, mu_r=3 - 4j)
    # sqrt((3 - 4j)*(3 - 4j)) = 3 - 4j
    assert_k0(media, (3 - 4j) * 2 * np.pi * F_HZ / C)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"r": 5e-3},
        {"r": 1.195e-3, "mode_type": "tm", "m": 0, "n": 1},
        {"r": 3e-3, "mode_type": "te", "m": 2, "n": 2},
        {"r": 1.195e-3, "rho": 1.7e-8},
        {"r": 1.195e-3, "z0_port": 50},
        {"r": 1.195e-3, "z0_override": 75},
    ],
)
def test_k0_independent_of_geometry_mode_walls_and_impedance(kwargs):
    media = CircularWaveguide(make_freq(), **kwargs)
    # k0 depends only on w, ep and mu: 2*pi*f/299792458
    assert_k0(media, 2 * np.pi * F_HZ / C)


def test_k0_below_cutoff_is_unchanged():
    # TE11, r = 1 mm: f_c = 1.8412*299792458/(2*pi*1e-3) is about 87.8 GHz
    media = CircularWaveguide(make_freq(), r=1e-3)
    # k0 is still 2*pi*f/299792458 at 80 GHz
    assert_k0(media, 2 * np.pi * F_HZ / C)


def test_k0_matches_documented_formula_using_ep_and_mu():
    media = CircularWaveguide(make_freq(), r=1.195e-3, ep_r=2.5, mu_r=1.5)
    # k0 = 2*pi*f*sqrt(ep*mu)
    expected = 2 * np.pi * F_HZ * np.sqrt(media.ep * media.mu)
    assert_k0(media, expected)


# LOOKS WRONG: the `rho` property is documented as "conductivity of sidewalls in ohm*m", but I would expect "resistivity", as ohm*m is its unit and the constructor calls it resistivity.
# LOOKS WRONG: the class table gives `gamma` as the longitudinal wave number k_z, but I would expect the propagation constant gamma = j*k_z, as the two differ by a factor of j.
# LOOKS WRONG: the class table lists transverse wave numbers `kx` and `ky`, but I would expect only the radial cutoff wave number `kc`, as kx and ky belong to rectangular waveguides.
