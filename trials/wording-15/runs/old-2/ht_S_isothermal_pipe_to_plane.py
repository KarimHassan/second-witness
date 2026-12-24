import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_plane


def test_docstring_example():
    # 2Z/D = 200; acosh(200) = ln(200 + sqrt(39999)) = 5.9914583
    # S = 6*pi / 5.9914583 = 3.1460715
    assert S_isothermal_pipe_to_plane(1, 100, 3) == pytest.approx(3.146071454894645, rel=1e-12)


def test_acosh_equal_ln2():
    # D=1, Z=0.625: 2Z/D = 5/4; acosh = ln(5/4 + 3/4) = ln 2
    # S = 2*pi*1 / ln 2
    assert S_isothermal_pipe_to_plane(1.0, 0.625, 1.0) == pytest.approx(2*np.pi/np.log(2), rel=1e-12)


def test_acosh_equal_ln3_with_length():
    # D=3, Z=2.5: 2Z/D = 5/3; acosh = ln(5/3 + 4/3) = ln 3
    # S = 2*pi*7 / ln 3
    assert S_isothermal_pipe_to_plane(3.0, 2.5, 7.0) == pytest.approx(14*np.pi/np.log(3), rel=1e-12)


def test_acosh_equal_ln4():
    # D=0.8, Z=0.85: 2Z/D = 17/8; acosh = ln(17/8 + 15/8) = ln 4
    # S = 2*pi*2 / ln 4
    assert S_isothermal_pipe_to_plane(0.8, 0.85, 2.0) == pytest.approx(4*np.pi/np.log(4), rel=1e-12)


def test_default_length_is_one():
    # D=5, Z=6.5: 2Z/D = 13/5; acosh = ln(13/5 + 12/5) = ln 5
    # S = 2*pi*1 / ln 5
    assert S_isothermal_pipe_to_plane(5.0, 6.5) == pytest.approx(2*np.pi/np.log(5), rel=1e-12)


def test_acosh_equal_one():
    # D=2, Z=cosh(1): 2Z/D = cosh(1); acosh = 1
    # S = 2*pi*4 / 1 = 8*pi
    assert S_isothermal_pipe_to_plane(2.0, np.cosh(1.0), 4.0) == pytest.approx(8*np.pi, rel=1e-12)


def test_deeply_buried_pipe():
    # D=0.001, Z=500: 2Z/D = 1e6
    # acosh(1e6) = ln(2e6) - 1/(4e12), and S = 2*pi / acosh(1e6)
    expected = 2*np.pi/(np.log(2e6) - 2.5e-13)
    assert S_isothermal_pipe_to_plane(0.001, 500.0) == pytest.approx(expected, rel=1e-12)


def test_proportional_to_length():
    # S is proportional to L: S(L=12.5) = 12.5 * S(L=1)
    unit = S_isothermal_pipe_to_plane(0.5, 2.0, 1.0)
    assert S_isothermal_pipe_to_plane(0.5, 2.0, 12.5) == pytest.approx(12.5*unit, rel=1e-12)


def test_depends_only_on_depth_to_diameter_ratio():
    # 2Z/D = 8 in both cases, so S is the same for equal L
    small = S_isothermal_pipe_to_plane(0.1, 0.4, 3.0)
    large = S_isothermal_pipe_to_plane(10.0, 40.0, 3.0)
    assert small == pytest.approx(large, rel=1e-12)


def test_decreases_with_depth():
    # acosh(2Z/D) increases with Z, so S decreases
    values = [S_isothermal_pipe_to_plane(1.0, Z) for Z in (0.6, 1.0, 5.0, 50.0)]
    assert np.all(np.diff(values) < 0)

# LOOKS WRONG: the description says length L "must be provided", but the signature and parameter list make it optional with default 1; I would expect it to be described as optional, since the two statements contradict each other.
