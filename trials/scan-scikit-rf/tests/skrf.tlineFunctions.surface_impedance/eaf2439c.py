import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.constants import epsilon_0, mu_0

from skrf.tlineFunctions import surface_impedance

Z0 = np.sqrt(mu_0 / epsilon_0)  # 376.730 ohm
CU = {'sigma': 58e6}
AU = {'sigma': 41.1e6}
NI = {'sigma': 14.5e6, 'mu_r': 20}


def eta_gamma(f, sigma=0.0, ep_r=1.0, mu_r=1.0):
    # eps = ep0*ep_r + sigma/(j w), mu = mu0*mu_r
    # eta = sqrt(mu/eps), gamma = j w sqrt(mu*eps)
    w = 2 * np.pi * f
    eps = epsilon_0 * ep_r + sigma / (1j * w)
    mu = mu_0 * mu_r
    return np.sqrt(mu / eps), 1j * w * np.sqrt(mu * eps)


def line(z_load, eta, gamma, d):
    # Z = eta (ZL + eta tanh(g d)) / (eta + ZL tanh(g d))
    t = np.tanh(gamma * d)
    return eta * (z_load + eta * t) / (eta + z_load * t)


def absorbed(z):
    # 1 - |(Z - Z0)/(Z + Z0)|^2. A lossless vacuum length in front of the
    # surface leaves this unchanged, so it does not depend on the reference plane.
    return 4 * np.real(z) * Z0 / np.abs(z + Z0) ** 2


def graded_reference(f, mats, cdfs, lo, hi, n=20000):
    # independent solution: mu(x), eps(x) graded by the CDFs, midpoint slices
    w = 2 * np.pi * f
    dx = (hi - lo) / n
    x = lo + dx * (np.arange(n) + 0.5)
    eps_m = [epsilon_0 * m.get('ep_r', 1) + m.get('sigma', 0) / (1j * w) for m in mats]
    mu_m = [mu_0 * m.get('mu_r', 1) for m in mats]
    eps = np.full(n, eps_m[0], dtype=complex)
    mu = np.full(n, mu_m[0], dtype=complex)
    for k, cdf in enumerate(cdfs):
        c = cdf(x)
        eps += (eps_m[k + 1] - eps_m[k]) * c
        mu += (mu_m[k + 1] - mu_m[k]) * c
    eta = np.sqrt(mu / eps)
    t = np.tanh(1j * w * np.sqrt(mu * eps) * dx)
    z = np.sqrt(mu_m[-1] / eps_m[-1])
    for e, th in zip(eta[::-1], t[::-1]):
        z = e * (z + e * th) / (e + z * th)
    return z


@pytest.mark.parametrize('f', [1e6, 1e9, 10e9, 100e9])
def test_smooth_conductor_is_intrinsic_impedance(f):
    # Zs = sqrt(mu0 / (ep0 + sigma/(j w)))
    expected = eta_gamma(f, sigma=58e6)[0]
    np.testing.assert_allclose(surface_impedance(f, CU), expected, rtol=1e-6)


def test_smooth_conductor_classic_skin_effect():
    f = np.array([1e8, 1e9, 1e10])
    # (1+j) sqrt(pi f mu0 / sigma); at 10 GHz = 0.02609 (1+j)
    expected = (1 + 1j) * np.sqrt(np.pi * f * mu_0 / 58e6)
    np.testing.assert_allclose(surface_impedance(f, CU), expected, rtol=1e-6)


def test_smooth_magnetic_conductor():
    # (1+j) sqrt(pi*10e9*20*mu0/14.5e6) = 0.2334 (1+j)
    expected = (1 + 1j) * np.sqrt(np.pi * 10e9 * 20 * mu_0 / 14.5e6)
    np.testing.assert_allclose(surface_impedance(10e9, NI), expected, rtol=1e-5)


def test_single_dict_is_shorthand_for_vacuum_above():
    a = surface_impedance(10e9, CU, rms_roughness=0.3e-6)
    b = surface_impedance(10e9, [{}, CU], rms_roughness=0.3e-6)
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_smooth_lossless_dielectric_halfspace():
    # Z0/sqrt(4) = 188.365
    np.testing.assert_allclose(surface_impedance(10e9, {'ep_r': 4}), Z0 / 2, rtol=1e-8)


def test_smooth_lossy_dielectric_halfspace():
    # Z0/sqrt(4 - 0.4j)
    expected = Z0 / np.sqrt(4 - 0.4j)
    z = surface_impedance(10e9, {'ep_r': 4 - 0.4j})
    np.testing.assert_allclose(z, expected, rtol=1e-8)


@pytest.mark.parametrize('rms', [0, 1e-6])
def test_identical_vacuum_is_matched(rms):
    # no material contrast: Zs = Z0 = 376.730
    z = surface_impedance(10e9, [{}, {}], rms_roughness=rms)
    np.testing.assert_allclose(z, Z0, rtol=1e-6)


def test_outer_medium_does_not_change_smooth_conductor():
    z = surface_impedance(10e9, [{'ep_r': 3.2}, CU])
    np.testing.assert_allclose(z, eta_gamma(10e9, sigma=58e6)[0], rtol=1e-6)


def test_quarter_wave_transformer():
    f = 10e9
    # quarter wave in ep_r=4: d = c/(4 f sqrt(4))
    d = 1 / (4 * f * np.sqrt(mu_0 * epsilon_0 * 4))
    z = surface_impedance(f, [{}, {'ep_r': 4}, {'ep_r': 16}], boundary_loc=[0, d])
    # eta1^2/etaL = (Z0/2)^2/(Z0/4) = Z0
    np.testing.assert_allclose(z, Z0, rtol=1e-6)


def test_smooth_enig_stack_matches_cascade():
    f = np.array([1e9, 10e9, 50e9])
    eta_au, g_au = eta_gamma(f, sigma=41.1e6)
    eta_ni, g_ni = eta_gamma(f, sigma=14.5e6, mu_r=20)
    eta_cu = eta_gamma(f, sigma=58e6)[0]
    # copper -> 4 um nickel -> 0.05 um gold; at 10 GHz about 0.190+0.099j
    expected = line(line(eta_cu, eta_ni, g_ni, 4e-6), eta_au, g_au, 0.05e-6)
    z = surface_impedance(f, [{}, AU, NI, CU], boundary_loc=[0, 0.05e-6, 4.05e-6])
    np.testing.assert_allclose(z, expected, rtol=1e-5)


def test_layer_of_same_material_as_substrate():
    z = surface_impedance(10e9, [{}, CU, CU], boundary_loc=[0, 1e-6])
    np.testing.assert_allclose(z, eta_gamma(10e9, sigma=58e6)[0], rtol=1e-6)


def test_thick_layer_hides_substrate():
    # 50 um gold is about 64 skin depths at 10 GHz
    z = surface_impedance(10e9, [{}, AU, NI], boundary_loc=[0, 50e-6])
    np.testing.assert_allclose(z, eta_gamma(10e9, sigma=41.1e6)[0], rtol=1e-6)


def test_vanishing_roughness_approaches_smooth():
    z = surface_impedance(10e9, CU, rms_roughness=1e-12)
    np.testing.assert_allclose(z, eta_gamma(10e9, sigma=58e6)[0], rtol=1e-3)


def test_array_frequency_matches_scalar_calls():
    f = np.array([1e9, 10e9, 40e9])
    z = surface_impedance(f, CU, rms_roughness=0.5e-6)
    assert z.shape == f.shape
    single = [surface_impedance(x, CU, rms_roughness=0.5e-6) for x in f]
    np.testing.assert_allclose(z, single, rtol=1e-5)


def test_scalar_input_gives_scalar():
    assert np.ndim(surface_impedance(10e9, CU)) == 0


def test_frequency_dependent_material_values():
    f = np.array([1e9, 10e9])
    sigma = np.array([58e6, 41.1e6])
    expected = eta_gamma(f, sigma=sigma)[0]
    z = surface_impedance(f, {'sigma': sigma})
    np.testing.assert_allclose(z, expected, rtol=1e-6)


@pytest.mark.parametrize('f', [1e9, 10e9, 50e9])
def test_rough_normal_boundary_absorption(f):
    s = 1e-6
    ref = graded_reference(f, [{}, CU], [lambda x: stats.norm.cdf(x, 0, s)], -8 * s, 8 * s)
    z = surface_impedance(f, CU, rms_roughness=s)
    np.testing.assert_allclose(absorbed(z), absorbed(ref), rtol=1e-4)


def test_rough_uniform_boundary_absorption():
    s = 1e-6
    # uniform with std s spans +-sqrt(3) s
    a = np.sqrt(3) * s
    cdf = lambda x: np.clip((x + a) / (2 * a), 0, 1)
    ref = graded_reference(10e9, [{}, CU], [cdf], -a, a)
    z = surface_impedance(10e9, CU, rms_roughness=s, distribution='uniform')
    np.testing.assert_allclose(absorbed(z), absorbed(ref), rtol=1e-4)


def test_rough_two_boundary_stack_absorption():
    s, d = 0.3e-6, 2e-6
    cdfs = [lambda x: stats.norm.cdf(x, 0, s), lambda x: stats.norm.cdf(x, d, s)]
    ref = graded_reference(10e9, [{}, NI, CU], cdfs, -8 * s, d + 8 * s)
    z = surface_impedance(10e9, [{}, NI, CU], rms_roughness=s, boundary_loc=[0, d])
    np.testing.assert_allclose(absorbed(z), absorbed(ref), rtol=1e-4)


def test_scalar_roughness_applies_to_all_boundaries():
    mats = [{}, AU, CU]
    a = surface_impedance(10e9, mats, rms_roughness=0.1e-6, boundary_loc=[0, 1e-6])
    b = surface_impedance(10e9, mats, rms_roughness=[0.1e-6, 0.1e-6],
                          boundary_loc=[0, 1e-6])
    np.testing.assert_allclose(a, b, rtol=1e-10)


@pytest.mark.parametrize('name, frozen', [
    ('norm', stats.norm(3, 7)),
    ('uniform', stats.uniform(2, 5)),
    ('rayleigh', stats.rayleigh(1, 4)),
])
def test_named_and_rescaled_frozen_distribution_agree(name, frozen):
    a = surface_impedance(10e9, CU, rms_roughness=0.5e-6, distribution=name)
    b = surface_impedance(10e9, CU, rms_roughness=0.5e-6, distribution=frozen)
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_frozen_shape_distribution_is_shifted_and_scaled():
    s = 0.5e-6
    # gamma(2): mean 2, std sqrt(2) -> scale s/sqrt(2), loc -2*s/sqrt(2)
    cdf = lambda x: stats.gamma.cdf(x, 2, loc=-np.sqrt(2) * s, scale=s / np.sqrt(2))
    ref = graded_reference(10e9, [{}, CU], [cdf], -2 * s, 25 * s, n=40000)
    z = surface_impedance(10e9, CU, rms_roughness=s, distribution=stats.gamma(2))
    np.testing.assert_allclose(absorbed(z), absorbed(ref), rtol=1e-4)


def test_callable_distribution():
    def cdf(x, rms_roughness, boundary_loc):
        return stats.norm.cdf(x, loc=boundary_loc, scale=rms_roughness)

    a = surface_impedance(10e9, CU, rms_roughness=0.5e-6, distribution=cdf)
    b = surface_impedance(10e9, CU, rms_roughness=0.5e-6)
    np.testing.assert_allclose(absorbed(a), absorbed(b), rtol=1e-4)


def test_distribution_list_applies_per_boundary():
    kw = dict(rms_roughness=0.1e-6, boundary_loc=[0, 2e-6])
    a = surface_impedance(10e9, [{}, AU, CU], distribution=['norm', 'norm'], **kw)
    b = surface_impedance(10e9, [{}, AU, CU], distribution='norm', **kw)
    np.testing.assert_allclose(a, b, rtol=1e-10)


def test_crossing_cdfs_warn():
    with pytest.warns(RuntimeWarning):
        surface_impedance(10e9, [{}, AU, CU], rms_roughness=[1e-9, 1e-6],
                          boundary_loc=[0, 10e-9])


def test_well_formed_stack_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        surface_impedance(10e9, [{}, AU, CU], rms_roughness=0.05e-6,
                          boundary_loc=[0, 2e-6])


def check_printed(z, expected):
    # values printed to 4 decimals in the documentation
    assert np.real(z) == pytest.approx(expected.real, abs=5.1e-5)
    assert np.imag(z) == pytest.approx(expected.imag, abs=5.1e-5)


def test_example_smooth_copper():
    check_printed(surface_impedance(10e9, CU), 0.0261 + 0.0261j)


def test_example_rough_copper():
    check_printed(surface_impedance(10e9, CU, rms_roughness=1e-6), 0.0630 + 0.3356j)


def test_example_enig():
    z = surface_impedance(10e9, [{}, AU, NI, CU], rms_roughness=5e-9,
                          boundary_loc=[0, 0.05e-6, 4.05e-6])
    check_printed(z, 0.1895 + 0.1012j)


def test_example_substrate_side():
    f = np.logspace(9, 11, 201)
    z = surface_impedance(f, [{'ep_r': 3.2}, CU], rms_roughness=0.5e-6)
    check_printed(z[-1], 0.2743 + 1.5154j)


# LOOKS WRONG: "A layer thinner than the roughness of its boundaries lets their CDFs cross", I would expect crossing only when the boundaries differ in rms or distribution shape, because equal CDFs shifted to increasing locations stay ordered however thin the layer is.

# NOT SETTLED: The reference plane of Zs for a rough surface is not stated (the example reactances suggest it lies several rms above the mean boundary); at what depth is Zs evaluated, and should the vacuum or dielectric length above the mean surface be de-embedded?
