import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_plane


def test_documented_example():
    # 2*pi*3 / acosh(2*100/1) = 18.849556 / acosh(200)
    # = 18.849556 / 5.991458 = 3.146071
    result = S_isothermal_pipe_to_plane(1, 100, 3)
    assert result == pytest.approx(3.146071454894645, rel=1e-12)


def test_ratio_two():
    # 2Z/D = 2; acosh(2) = ln(2 + sqrt(3)) = 1.316958
    # S = 6.283185 / 1.316958 = 4.7710
    expected = 2 * np.pi / np.log(2 + np.sqrt(3))
    assert S_isothermal_pipe_to_plane(1, 1, 1) == pytest.approx(expected, rel=1e-12)


def test_ratio_five_quarters():
    # 2Z/D = 2*1.25/2 = 1.25; acosh(1.25) = ln(1.25 + 0.75) = ln(2)
    # S = 2*pi*5 / 0.693147 = 45.3236
    expected = 10 * np.pi / np.log(2)
    assert S_isothermal_pipe_to_plane(2, 1.25, 5) == pytest.approx(expected, rel=1e-12)


def test_ratio_five_thirds():
    # 2Z/D = 2*0.5/0.6 = 5/3; acosh(5/3) = ln(5/3 + 4/3) = ln(3)
    # S = 2*pi*2 / 1.098612 = 11.4384
    expected = 4 * np.pi / np.log(3)
    assert S_isothermal_pipe_to_plane(0.6, 0.5, 2) == pytest.approx(expected, rel=1e-12)


def test_default_length_is_one():
    # 2Z/D = 2.6; acosh(2.6) = ln(2.6 + 2.4) = ln(5)
    # S = 6.283185 / 1.609438 = 3.9039
    expected = 2 * np.pi / np.log(5)
    assert S_isothermal_pipe_to_plane(1, 1.3) == pytest.approx(expected, rel=1e-12)


def test_deeply_buried_pipe():
    # 2Z/D = 20000; acosh(x) is approximately ln(2x) = ln(40000) = 10.596635
    # S = 6.283185 / 10.596635 = 0.59294 (approximation error below 1e-9)
    expected = 2 * np.pi / np.log(40000)
    assert S_isothermal_pipe_to_plane(0.1, 1000) == pytest.approx(expected, rel=1e-8)


def test_proportional_to_length():
    # S is linear in L: S(L=7.5) = 7.5 * S(L=1)
    unit = S_isothermal_pipe_to_plane(0.5, 2, 1)
    assert S_isothermal_pipe_to_plane(0.5, 2, 7.5) == pytest.approx(7.5 * unit, rel=1e-12)


def test_depends_only_on_depth_to_diameter_ratio():
    # 2Z/D = 8 in both cases, so S is the same for equal L
    small = S_isothermal_pipe_to_plane(0.1, 0.4, 3)
    large = S_isothermal_pipe_to_plane(10, 40, 3)
    assert small == pytest.approx(large, rel=1e-12)


def test_decreases_with_depth():
    # acosh increases with its argument, so S falls as Z grows
    values = [S_isothermal_pipe_to_plane(1, Z) for Z in (0.6, 1, 5, 50, 500)]
    assert np.all(np.diff(values) < 0)


# WORDING: "Length `L` must be provided, but can be set to 1" conflicts with the signature's default, and should read "Length `L` is optional and defaults to 1".
