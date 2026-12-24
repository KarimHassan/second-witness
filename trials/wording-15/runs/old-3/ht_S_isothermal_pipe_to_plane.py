import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_plane


def test_documented_example():
    # 2*pi*3 / acosh(2*100/1) = 18.849555921538759 / acosh(200)
    # acosh(200) = ln(200 + sqrt(39999)) = 5.991458...; quotient = 3.146071...
    result = S_isothermal_pipe_to_plane(1, 100, 3)
    assert result == pytest.approx(3.146071454894645, rel=1e-12)


def test_ratio_two():
    # 2Z/D = 2; acosh(2) = ln(2 + sqrt(3)); S = 2*pi*1 / ln(2 + sqrt(3))
    expected = 2 * np.pi / np.log(2 + np.sqrt(3))
    assert S_isothermal_pipe_to_plane(1, 1, 1) == pytest.approx(expected, rel=1e-12)


def test_ratio_five():
    # 2Z/D = 2*5/2 = 5; acosh(5) = ln(5 + sqrt(24)); S = 8*pi / ln(5 + sqrt(24))
    expected = 8 * np.pi / np.log(5 + np.sqrt(24))
    assert S_isothermal_pipe_to_plane(2, 5, 4) == pytest.approx(expected, rel=1e-12)


def test_ratio_five_quarters():
    # 2Z/D = 5/4; acosh(5/4) = ln(5/4 + 3/4) = ln(2); S = 14*pi / ln(2)
    expected = 14 * np.pi / np.log(2)
    assert S_isothermal_pipe_to_plane(4, 2.5, 7) == pytest.approx(expected, rel=1e-12)


def test_ratio_five_thirds():
    # 2Z/D = 10/6 = 5/3; acosh(5/3) = ln(5/3 + 4/3) = ln(3); S = 4*pi / ln(3)
    expected = 4 * np.pi / np.log(3)
    assert S_isothermal_pipe_to_plane(6, 5, 2) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("a", [0.1, 0.5, 1.0, 3.0, 10.0])
def test_inverse_cosh_construction(a):
    # Z = D*cosh(a)/2 gives acosh(2Z/D) = a, so S = 2*pi*L/a
    D, L = 0.3, 2.5
    Z = D * np.cosh(a) / 2
    expected = 2 * np.pi * L / a
    assert S_isothermal_pipe_to_plane(D, Z, L) == pytest.approx(expected, rel=1e-10)


def test_default_length_is_one():
    # 2Z/D = 5/4, L = 1; S = 2*pi / ln(2)
    expected = 2 * np.pi / np.log(2)
    assert S_isothermal_pipe_to_plane(4, 2.5) == pytest.approx(expected, rel=1e-12)


def test_keyword_arguments():
    # 2Z/D = 5/3, L = 3; S = 6*pi / ln(3)
    expected = 6 * np.pi / np.log(3)
    result = S_isothermal_pipe_to_plane(L=3, Z=5, D=6)
    assert result == pytest.approx(expected, rel=1e-12)


def test_close_to_plane():
    # x = 2Z/D = 1.0001; acosh(x) = ln(x + sqrt((x - 1)*(x + 1)))
    # = ln(1.0001 + sqrt(0.0001 * 2.0001)); S = 2*pi / that
    expected = 2 * np.pi / np.log(1.0001 + np.sqrt(0.0001 * 2.0001))
    assert S_isothermal_pipe_to_plane(2, 1.0001) == pytest.approx(expected, rel=1e-9)


def test_deep_pipe_limit():
    # For Z >> D, acosh(2Z/D) -> ln(4Z/D) = ln(40000); S -> 2*pi / ln(40000)
    # The relative error of this limit here is about 6e-11
    expected = 2 * np.pi / np.log(40000)
    assert S_isothermal_pipe_to_plane(1, 10000) == pytest.approx(expected, rel=1e-9)


def test_proportional_to_length():
    # S is linear in L, so S(L=12) = 12 * S(L=1)
    unit = S_isothermal_pipe_to_plane(0.5, 2)
    assert S_isothermal_pipe_to_plane(0.5, 2, 12) == pytest.approx(12 * unit, rel=1e-12)


def test_depends_only_on_depth_to_diameter_ratio():
    # 2Z/D = 8 in both cases, so S is identical for equal L
    small = S_isothermal_pipe_to_plane(0.25, 1, 3)
    large = S_isothermal_pipe_to_plane(25, 100, 3)
    assert small == pytest.approx(large, rel=1e-12)


def test_decreases_with_distance():
    # acosh increases with its argument, so S falls as Z grows
    values = [S_isothermal_pipe_to_plane(1, Z) for Z in (0.6, 1, 2, 10, 100)]
    assert np.all(np.diff(values) < 0)


# LOOKS WRONG: the example uses D=1, Z=100, L=3, I would expect a length far greater than the diameter and depth, because the Notes require L much larger than D and this two-dimensional result neglects end effects.
# LOOKS WRONG: L=1 is said to give a "dimensionless shape factor" while S is documented in [m], I would expect S/L to be called the dimensionless (per unit length) value, because setting L to 1 m does not remove the unit.
