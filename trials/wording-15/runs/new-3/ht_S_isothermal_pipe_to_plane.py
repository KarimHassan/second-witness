import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_plane


def test_documented_example():
    # acosh(2*100/1) = ln(200 + sqrt(39999)) = 5.99145...
    # S = 2*pi*3 / 5.99145... = 3.14607...
    result = S_isothermal_pipe_to_plane(1, 100, 3)
    assert result == pytest.approx(3.146071454894645, rel=1e-12)


def test_ratio_five_quarters():
    # 2Z/D = 10/8 = 5/4; acosh(5/4) = ln(5/4 + 3/4) = ln 2
    # S = 2*pi*1 / ln 2
    result = S_isothermal_pipe_to_plane(8.0, 5.0, 1.0)
    assert result == pytest.approx(2 * np.pi / np.log(2), rel=1e-12)


def test_ratio_five_thirds_with_length():
    # 2Z/D = 10/6 = 5/3; acosh(5/3) = ln(5/3 + 4/3) = ln 3
    # S = 2*pi*10 / ln 3
    result = S_isothermal_pipe_to_plane(6.0, 5.0, 10.0)
    assert result == pytest.approx(20 * np.pi / np.log(3), rel=1e-12)


def test_ratio_chosen_as_cosh_two():
    # D = 2, Z = cosh(2), so 2Z/D = cosh(2) and acosh(2Z/D) = 2
    # S = 2*pi*7 / 2 = 7*pi
    result = S_isothermal_pipe_to_plane(2.0, np.cosh(2.0), 7.0)
    assert result == pytest.approx(7 * np.pi, rel=1e-12)


def test_default_length_is_one():
    # 2Z/D = 5/4, L = 1, so S = 2*pi / ln 2
    result = S_isothermal_pipe_to_plane(8.0, 5.0)
    assert result == pytest.approx(2 * np.pi / np.log(2), rel=1e-12)


def test_keyword_arguments():
    # 2Z/D = 10/6 = 5/3, so S = 2*pi*4 / ln 3
    result = S_isothermal_pipe_to_plane(L=4.0, Z=5.0, D=6.0)
    assert result == pytest.approx(8 * np.pi / np.log(3), rel=1e-12)


@pytest.mark.parametrize("length", [0.5, 2.0, 37.0, 1000.0])
def test_linear_in_length(length):
    # 2Z/D = 5/4, so S = 2*pi*length / ln 2
    result = S_isothermal_pipe_to_plane(8.0, 5.0, length)
    assert result == pytest.approx(2 * np.pi * length / np.log(2), rel=1e-12)


@pytest.mark.parametrize("scale", [1e-3, 0.1, 25.0, 1e4])
def test_depends_only_on_z_over_d(scale):
    # Scaling D and Z together keeps 2Z/D = 5/4, so S = 2*pi*3 / ln 2
    result = S_isothermal_pipe_to_plane(8.0 * scale, 5.0 * scale, 3.0)
    assert result == pytest.approx(6 * np.pi / np.log(2), rel=1e-12)


def test_deeply_buried_pipe():
    # 2Z/D = 2e6; for large x, acosh(x) = ln(2x) to within about 1/(4x^2) = 6e-14
    # S = 2*pi / ln(4e6)
    result = S_isothermal_pipe_to_plane(1.0, 1e6)
    assert result == pytest.approx(2 * np.pi / np.log(4e6), rel=1e-12)


def test_shape_factor_decreases_with_distance():
    # acosh(2Z/D) increases with Z, so S = 2*pi/acosh(2Z/D) decreases
    values = [S_isothermal_pipe_to_plane(1.0, z) for z in [0.6, 1.0, 5.0, 50.0]]
    assert np.all(np.diff(values) < 0)


# WORDING: the parameter is named `Z` but the equation writes `z`, and the equation should use the same symbol (or state that they are the same).
# WORDING: setting L = 1 is said to give a "dimensionless shape factor", and it would be clearer to call this the shape factor per unit length (S/L).
