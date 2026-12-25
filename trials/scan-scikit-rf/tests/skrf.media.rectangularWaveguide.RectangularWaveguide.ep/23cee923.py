import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

# Vacuum permittivity in F/m (CODATA 2018). CODATA 2022 differs by about 7e-10
# relative, which is well inside RTOL.
EPS_0 = 8.8541878128e-12
RTOL = 1e-8
NPOINTS = 5


def make_frequency():
    return Frequency(75, 110, NPOINTS, unit="GHz")


def make_guide(**kwargs):
    kwargs.setdefault("a", 2.54e-3)
    return RectangularWaveguide(make_frequency(), **kwargs)


def assert_permittivity(actual, expected):
    # A scalar and a per-frequency vector of equal values are both accepted.
    expected = np.broadcast_to(expected, (NPOINTS,))
    actual = np.broadcast_to(actual, (NPOINTS,))
    # atol=0: the default absolute tolerance is larger than the values tested.
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0)


def test_default_filling_is_vacuum_permittivity():
    # ep_r = 1 by default: 1 * 8.8541878128e-12 = 8.8541878128e-12 F/m
    assert_permittivity(make_guide().ep, 8.8541878128e-12)


@pytest.mark.parametrize(
    "ep_r, expected",
    [
        (2, 1.77083756256e-11),      # 2 * 8.8541878128e-12
        (2.1, 1.859379440688e-11),   # 2.1 * 8.8541878128e-12
        (9.8, 8.677104056544e-11),   # 9.8 * 8.8541878128e-12
    ],
)
def test_real_scalar_ep_r(ep_r, expected):
    assert_permittivity(make_guide(ep_r=ep_r).ep, expected)


def test_complex_scalar_ep_r():
    # (2.2 - 0.01j) * 8.8541878128e-12
    #   = 1.947921318816e-11 - 8.8541878128e-14j
    expected = 1.947921318816e-11 - 8.8541878128e-14j
    assert_permittivity(make_guide(ep_r=2.2 - 0.01j).ep, expected)


def test_array_ep_r_is_applied_per_frequency():
    ep_r = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # [1, 2, 3, 4, 5] * 8.8541878128e-12
    expected = np.array([
        8.8541878128e-12,
        1.77083756256e-11,
        2.65625634384e-11,
        3.54167512512e-11,
        4.4270939064e-11,
    ])
    assert_permittivity(make_guide(ep_r=ep_r).ep, expected)


def test_complex_array_ep_r():
    ep_r = np.array([2 - 0.1j, 2 - 0.2j, 3 - 0.3j, 3 - 0.4j, 4 - 0.5j])
    # real parts: [2, 2, 3, 3, 4] * 8.8541878128e-12
    # imaginary parts: -[0.1, 0.2, 0.3, 0.4, 0.5] * 8.8541878128e-12
    expected = np.array([
        1.77083756256e-11 - 8.8541878128e-13j,
        1.77083756256e-11 - 1.77083756256e-12j,
        2.65625634384e-11 - 2.65625634384e-12j,
        2.65625634384e-11 - 3.54167512512e-12j,
        3.54167512512e-11 - 4.4270939064e-12j,
    ])
    assert_permittivity(make_guide(ep_r=ep_r).ep, expected)


def test_list_ep_r_is_accepted_as_array_like():
    # [2, 2, 4, 4, 10] * 8.8541878128e-12
    expected = [
        1.77083756256e-11,
        1.77083756256e-11,
        3.54167512512e-11,
        3.54167512512e-11,
        8.8541878128e-11,
    ]
    assert_permittivity(make_guide(ep_r=[2, 2, 4, 4, 10]).ep, expected)


def test_dielectric_dict_sets_permittivity():
    # (3 - 0.03j) * 8.8541878128e-12
    #   = 2.65625634384e-11 - 2.65625634384e-13j
    expected = 2.65625634384e-11 - 2.65625634384e-13j
    guide = make_guide(dielectric={"ep_r": 3 - 0.03j})
    assert_permittivity(guide.ep, expected)


def test_dielectric_dict_without_ep_r_defaults_to_one():
    # ep_r defaults to 1 in the dict: 1 * 8.8541878128e-12
    guide = make_guide(dielectric={"mu_r": 2})
    assert_permittivity(guide.ep, 8.8541878128e-12)


def test_permittivity_does_not_depend_on_mu_r():
    # 4 * 8.8541878128e-12 = 3.54167512512e-11, whatever mu_r is
    assert_permittivity(make_guide(ep_r=4, mu_r=7).ep, 3.54167512512e-11)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a": 3.0988e-3, "b": 1.5494e-3},
        {"m": 2, "n": 0},
        {"rho": None},
        {"rho": 1e-7},
    ],
)
def test_permittivity_does_not_depend_on_geometry_mode_or_walls(kwargs):
    # 2.5 * 8.8541878128e-12 = 2.2135469532e-11
    assert_permittivity(make_guide(ep_r=2.5, **kwargs).ep, 2.2135469532e-11)
