import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

# mu_0 = 4*pi*1e-7 = 1.25663706143...e-6 H/m.
# The measured (CODATA) values differ from this by less than 2e-9 relative,
# so RTOL accepts either definition.
MU_0 = 4e-7 * np.pi
RTOL = 1e-8
NPOINTS = 5


def make_frequency():
    return Frequency(75, 110, NPOINTS, unit="GHz")


def make_guide(**kwargs):
    kwargs.setdefault("a", 2.54e-3)
    return RectangularWaveguide(make_frequency(), **kwargs)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0)


def test_default_mu_is_vacuum_permeability():
    # mu_r = 1: 1 * 4*pi*1e-7 = 1.2566370614e-6 H/m
    check(make_guide().mu, 1.2566370614359173e-6)


@pytest.mark.parametrize(
    "mu_r, expected",
    [
        (2, 2.5132741228718346e-6),       # 2 * 1.2566370614359173e-6
        (2.5, 3.1415926535897933e-6),     # 2.5 * 1.2566370614359173e-6
        (0.5, 6.283185307179587e-7),      # 0.5 * 1.2566370614359173e-6
        (1000, 1.2566370614359173e-3),    # 1000 * 1.2566370614359173e-6
    ],
)
def test_scalar_mu_r(mu_r, expected):
    check(make_guide(mu_r=mu_r).mu, expected)


def test_complex_mu_r():
    # (2 - 0.1j) * mu_0 = 2*mu_0 - 0.1j*mu_0
    expected = 2.5132741228718346e-6 - 1.2566370614359173e-7j
    check(make_guide(mu_r=2 - 0.1j).mu, expected)


def test_array_mu_r():
    mu_r = np.array([1.0, 1.5, 2.0, 3.0, 4.0])
    # each element times mu_0 = 1.2566370614359173e-6
    expected = np.array([
        1.2566370614359173e-6,  # 1 * mu_0
        1.884955592153876e-6,   # 1.5 * mu_0
        2.5132741228718346e-6,  # 2 * mu_0
        3.7699111843077520e-6,  # 3 * mu_0
        5.026548245743669e-6,   # 4 * mu_0
    ])
    mu = make_guide(mu_r=mu_r).mu
    assert np.shape(mu) == (NPOINTS,)
    check(mu, expected)


def test_list_mu_r_is_accepted_as_array_like():
    mu = make_guide(mu_r=[1, 2, 3, 4, 5]).mu
    # [1, 2, 3, 4, 5] * mu_0
    expected = np.array([1, 2, 3, 4, 5]) * MU_0
    assert np.shape(mu) == (NPOINTS,)
    check(mu, expected)


def test_complex_array_mu_r():
    mu_r = np.array([1 - 0.1j, 2 - 0.2j, 3 - 0.3j, 4 - 0.4j, 5 - 0.5j])
    # element k is k * (1 - 0.1j) * mu_0, for k = 1..5
    expected = np.array([1, 2, 3, 4, 5]) * (1 - 0.1j) * MU_0
    check(make_guide(mu_r=mu_r).mu, expected)


def test_dielectric_mu_r():
    # 3 * mu_0 = 3.769911184307752e-6
    check(make_guide(dielectric={"mu_r": 3}).mu, 3.769911184307752e-6)


def test_dielectric_complex_mu_r():
    # (1.5 - 0.2j) * mu_0 = 1.5*mu_0 - 0.2j*mu_0
    expected = 1.884955592153876e-6 - 2.5132741228718346e-7j
    check(make_guide(dielectric={"mu_r": 1.5 - 0.2j}).mu, expected)


def test_dielectric_without_mu_r_defaults_to_one():
    # mu_r defaults to 1, so mu = mu_0; ep_r must not enter
    check(make_guide(dielectric={"ep_r": 4}).mu, 1.2566370614359173e-6)


def test_empty_dielectric_uses_default_mu_r():
    # both keys default to 1, so mu = mu_0
    check(make_guide(dielectric={}).mu, 1.2566370614359173e-6)


def test_mu_does_not_depend_on_ep_r():
    # 2 * mu_0 = 2.5132741228718346e-6 whatever ep_r is
    check(make_guide(mu_r=2, ep_r=9.8).mu, 2.5132741228718346e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a": 1.651e-3, "b": 0.8255e-3},
        {"m": 2, "n": 0},
        {"m": 0, "n": 1},
        {"rho": 0},
        {"rho": None},
        {"model": "marcuvitz"},
        {"wall_a": {"sigma": 1.6e7}, "wall_b": {"sigma": 4.1e7}},
    ],
)
def test_mu_depends_only_on_filling(kwargs):
    # 2 * mu_0 = 2.5132741228718346e-6 for any geometry, mode or wall
    check(make_guide(mu_r=2, **kwargs).mu, 2.5132741228718346e-6)


def test_wall_permeability_does_not_change_filling_mu():
    wall = {"sigma": 14.5e6, "mu_r": 20}
    # the filling has mu_r = 1, so mu = mu_0; the wall's mu_r = 20 is not the filling
    check(make_guide(wall_a=wall, wall_b=wall).mu, 1.2566370614359173e-6)


# NOT SETTLED: `dielectric` and a non-default `mu_r` can both be passed; should the dict override `mu_r` (including a dict with no 'mu_r' key), or is this an error?
