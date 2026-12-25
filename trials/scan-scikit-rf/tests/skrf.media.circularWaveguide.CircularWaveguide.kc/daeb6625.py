import numpy as np
import pytest
from scipy.special import jv, jvp

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide


def make_freq():
    return Frequency(88, 110, 101, "ghz")


def make_wg(**kwargs):
    return CircularWaveguide(make_freq(), **kwargs)


# Positive roots u_mn of J_m(x), from standard Bessel zero tables: (m, n, u_mn)
TM_ROOTS = [
    (0, 1, 2.404825557695773),
    (0, 2, 5.520078110286311),
    (0, 3, 8.653727912911013),
    (1, 1, 3.831705970207512),
    (1, 2, 7.015586669815619),
    (1, 3, 10.173468135062722),
    (2, 1, 5.135622301840683),
    (2, 2, 8.417244140399864),
    (3, 1, 6.380161895923984),
]

# Positive roots u'_mn of J_m'(x): (m, n, u'_mn).
# The trivial root at x = 0 is not counted (usual waveguide mode numbering).
TE_ROOTS = [
    (0, 1, 3.831705970207512),  # J0' = -J1, so this is the 1st root of J1
    (0, 2, 7.015586669815619),  # 2nd root of J1
    (1, 1, 1.841183781340659),
    (1, 2, 5.331442773525033),
    (1, 3, 8.536316366346286),
    (2, 1, 3.054236928227140),
    (2, 2, 6.706133194158459),
    (3, 1, 4.201188941210528),
]


@pytest.mark.parametrize("m, n, root", TM_ROOTS)
def test_kc_tm_is_bessel_root_over_radius(m, n, root):
    wg = make_wg(r=0.01, mode_type="tm", m=m, n=n)
    # kc = u_mn / R = root / 0.01 = 100 * root
    assert np.allclose(wg.kc, 100 * root, rtol=1e-8, atol=0)


@pytest.mark.parametrize("m, n, root", TE_ROOTS)
def test_kc_te_is_bessel_derivative_root_over_radius(m, n, root):
    wg = make_wg(r=0.01, mode_type="te", m=m, n=n)
    # kc = u'_mn / R = root / 0.01 = 100 * root
    assert np.allclose(wg.kc, 100 * root, rtol=1e-8, atol=0)


def test_kc_default_arguments_give_te11_of_unit_radius():
    wg = CircularWaveguide(make_freq())
    # defaults: r=1, te, m=1, n=1 -> 1.841183781340659 / 1
    assert np.allclose(wg.kc, 1.841183781340659, rtol=1e-8, atol=0)


def test_kc_documentation_example_radius():
    wg = make_wg(r=0.5 * 2.39e-3)
    # R = 1.195e-3 m, TE11: 1.841183781340659 / 1.195e-3 = 1540.7396 rad/m
    assert np.allclose(wg.kc, 1.841183781340659 / 1.195e-3, rtol=1e-8, atol=0)


@pytest.mark.parametrize("radius", [1e-4, 2.5e-3, 0.05, 1, 3])
def test_kc_is_inversely_proportional_to_radius(radius):
    wg = make_wg(r=radius, mode_type="tm", m=0, n=1)
    # kc * R = u_01 = 2.404825557695773
    assert np.allclose(wg.kc * radius, 2.404825557695773, rtol=1e-8, atol=0)


@pytest.mark.parametrize("m", [0, 1, 2, 5])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_kc_tm_satisfies_bessel_equation(m, n):
    wg = make_wg(r=0.02, mode_type="tm", m=m, n=n)
    # u = kc * R must satisfy J_m(u) = 0
    assert np.allclose(jv(m, wg.kc * 0.02), 0, atol=1e-8)


@pytest.mark.parametrize("m", [0, 1, 2, 5])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_kc_te_satisfies_bessel_derivative_equation(m, n):
    wg = make_wg(r=0.02, mode_type="te", m=m, n=n)
    u = wg.kc * 0.02
    # u = kc * R must be a nonzero root: J_m'(u) = 0 and u > 0
    assert np.all(u > 0.5)
    assert np.allclose(jvp(m, u), 0, atol=1e-8)


def test_kc_te01_equals_tm11():
    te01 = make_wg(r=0.003, mode_type="te", m=0, n=1)
    tm11 = make_wg(r=0.003, mode_type="tm", m=1, n=1)
    # both equal 3.831705970207512 / 0.003 = 1277.23532 rad/m
    expected = 3.831705970207512 / 0.003
    assert np.allclose(te01.kc, expected, rtol=1e-8, atol=0)
    assert np.allclose(tm11.kc, expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "material",
    [
        {"ep_r": 2.1},
        {"mu_r": 4.0},
        {"ep_r": 9.8, "mu_r": 2.0},
        {"rho": 1.7e-8},
    ],
)
def test_kc_depends_only_on_geometry_and_mode(material):
    wg = make_wg(r=0.01, mode_type="te", m=1, n=1, **material)
    # kc = 1.841183781340659 / 0.01 = 184.1183781340659
    assert np.allclose(wg.kc, 184.1183781340659, rtol=1e-8, atol=0)


def test_kc_does_not_depend_on_frequency():
    low = CircularWaveguide(Frequency(1, 2, 3, "ghz"), r=0.01)
    high = CircularWaveguide(Frequency(100, 200, 7, "ghz"), r=0.01)
    # both: 1.841183781340659 / 0.01 = 184.1183781340659
    assert np.allclose(low.kc, 184.1183781340659, rtol=1e-8, atol=0)
    assert np.allclose(high.kc, 184.1183781340659, rtol=1e-8, atol=0)


# LOOKS WRONG: the `rho` property is described as "conductivity of sidewalls in ohm*m", expected "resistivity", since ohm*m is the unit of resistivity and the class parameter says resistivity.
# LOOKS WRONG: the class table lists transverse wave numbers `kx` and `ky` for sides (a) and (b), expected only `kc`, since these describe a rectangular cross-section rather than a circular one.
# LOOKS WRONG: the class table and `gamma` docstring equate the propagation constant with the longitudinal wave number k_z, expected gamma = j*k_z (under the usual convention), since the two differ by a factor of j.
