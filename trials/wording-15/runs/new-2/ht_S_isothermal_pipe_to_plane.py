import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_plane


def test_docstring_example():
    # x = 2*100/1 = 200; acosh(200) = ln(200 + sqrt(39999)) = 5.991458...
    # S = 2*pi*3 / 5.991458... = 3.146071...
    assert S_isothermal_pipe_to_plane(1, 100, 3) == pytest.approx(3.146071454894645, rel=1e-12)


def test_acosh_argument_five_quarters():
    # x = 2*1.25/2 = 5/4; acosh = ln(5/4 + 3/4) = ln 2
    # S = 2*pi*1/ln 2 = 9.064720283654388
    assert S_isothermal_pipe_to_plane(2.0, 1.25, 1.0) == pytest.approx(9.064720283654388, rel=1e-12)


def test_acosh_argument_five_thirds():
    # x = 2*5/6 = 5/3; acosh = ln(5/3 + 4/3) = ln 3
    # S = 2*pi*4/ln 3
    expected = 8 * np.pi / np.log(3)
    assert S_isothermal_pipe_to_plane(6.0, 5.0, 4.0) == pytest.approx(expected, rel=1e-12)


def test_acosh_equal_to_one():
    # D = 2, Z = cosh(1), so x = cosh(1) and acosh(x) = 1
    # S = 2*pi*1/1 = 2*pi
    assert S_isothermal_pipe_to_plane(2.0, np.cosh(1.0), 1.0) == pytest.approx(2 * np.pi, rel=1e-12)


def test_default_length_is_one():
    # x = 2*1/1 = 2; acosh(2) = ln(2 + sqrt(3)); S = 2*pi*1/ln(2 + sqrt(3))
    expected = 2 * np.pi / np.log(2 + np.sqrt(3))
    assert S_isothermal_pipe_to_plane(1.0, 1.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("L", [0.5, 2.0, 37.0, 1000.0])
def test_proportional_to_length(L):
    # x = 2*5/8 = 5/4; acosh = ln 2; S = 2*pi*L/ln 2
    expected = 2 * np.pi * L / np.log(2)
    assert S_isothermal_pipe_to_plane(8.0, 5.0, L) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("scale", [1e-3, 0.1, 10.0, 1e3])
def test_depends_only_on_ratio_of_distance_to_diameter(scale):
    # x = 2*(1.25*scale)/(2*scale) = 5/4; S = 2*pi*3/ln 2
    expected = 6 * np.pi / np.log(2)
    result = S_isothermal_pipe_to_plane(2.0 * scale, 1.25 * scale, 3.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_deeply_buried_limit():
    # For x = 2Z/D >> 1, acosh(x) -> ln(2x) = ln(4Z/D)
    # Z = 1e4, D = 1: S = 2*pi/ln(4e4); relative error is about 2e-10
    expected = 2 * np.pi / np.log(4e4)
    assert S_isothermal_pipe_to_plane(1.0, 1e4) == pytest.approx(expected, rel=1e-8)


def test_shape_factor_decreases_with_distance():
    # acosh(2Z/D) increases with Z, so S = 2*pi*L/acosh(2Z/D) decreases
    values = [S_isothermal_pipe_to_plane(1.0, Z) for Z in [0.6, 1.0, 5.0, 50.0, 500.0]]
    assert np.all(np.diff(values) < 0)


# WORDING: the equation writes the distance as lowercase z, while the signature and parameter list call it Z.
# WORDING: "an infinite plane" does not say the plane's thermal condition, and it should read "an infinite isothermal plane".
