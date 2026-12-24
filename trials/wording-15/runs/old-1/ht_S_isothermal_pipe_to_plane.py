import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_plane


def test_documented_example():
    # 2*pi*3 / acosh(2*100/1) = 18.849555921538759 / 5.9914582970 = 3.1460714548...
    assert S_isothermal_pipe_to_plane(1, 100, 3) == pytest.approx(3.146071454894645, rel=1e-12)


def test_default_length_is_one():
    # 2Z/D = 1.25; acosh(1.25) = ln(1.25 + 0.75) = ln 2
    # S = 2*pi*1 / ln 2 = 9.064720283654388
    assert S_isothermal_pipe_to_plane(1.0, 0.625) == pytest.approx(9.064720283654388, rel=1e-12)


def test_non_unit_diameter_and_length():
    # 2Z/D = 2*(5/3)/2 = 5/3; acosh(5/3) = ln(5/3 + 4/3) = ln 3
    # S = 2*pi*4 / ln 3
    expected = 8 * np.pi / np.log(3)
    assert S_isothermal_pipe_to_plane(2.0, 5.0 / 3.0, 4.0) == pytest.approx(expected, rel=1e-12)


def test_keyword_arguments():
    # 2Z/D = 2*0.65/0.5 = 2.6; acosh(2.6) = ln(2.6 + 2.4) = ln 5
    # S = 2*pi*10 / ln 5
    expected = 20 * np.pi / np.log(5)
    result = S_isothermal_pipe_to_plane(D=0.5, Z=0.65, L=10.0)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("length", [0.1, 2.0, 250.0])
def test_proportional_to_length(length):
    # 2Z/D = 1.25, so S = 2*pi*L / ln 2
    expected = 2 * np.pi * length / np.log(2)
    assert S_isothermal_pipe_to_plane(1.0, 0.625, length) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("scale", [0.001, 1.0, 1000.0])
def test_depends_on_diameter_and_depth_only_through_ratio(scale):
    # 2*(0.625*scale)/(1*scale) = 1.25, so S = 2*pi / ln 2 for every scale
    expected = 2 * np.pi / np.log(2)
    result = S_isothermal_pipe_to_plane(1.0 * scale, 0.625 * scale, 1.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_deeply_buried_pipe():
    # 2Z/D = 2*5000/1 = 1e4; acosh(1e4) = ln(1e4 + sqrt(1e8 - 1))
    # = ln(2e4) - 2.5e-9 (series term 1/(4x^2))
    expected = 2 * np.pi / (np.log(2e4) - 2.5e-9)
    assert S_isothermal_pipe_to_plane(1.0, 5000.0) == pytest.approx(expected, rel=1e-12)


def test_shape_factor_decreases_with_depth():
    # acosh(2Z/D) increases with Z: ln 2 < ln 3 < ln 5, so S decreases
    values = [S_isothermal_pipe_to_plane(2.0, z) for z in (1.25, 5.0 / 3.0, 2.6)]
    assert values[0] > values[1] > values[2]


# LOOKS WRONG: setting L = 1 is said to give a dimensionless shape factor, but S is documented in metres; I would expect "S per unit length, S/L, is dimensionless", since L = 1 m leaves the unit unchanged.
