import math

import numpy as np
import pytest

from gstools.covmodel.tools import rad_fac

RADII = np.array([0.5, 1.0, 2.0, 3.0])


def _evaluate(dim, r):
    # A factor that is constant in r may be returned as a scalar, so broadcast it
    return np.broadcast_to(np.asarray(rad_fac(dim, r), dtype=float), r.shape)


def test_dim_1_counts_both_half_lines():
    # int_R f(|x|) dx = 2 * int_0^inf f(r) dr, so the factor is 2 at every radius
    expected = np.array([2.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(_evaluate(1, RADII), expected, rtol=1e-12)


def test_dim_2_is_circle_circumference():
    # 2*pi*r: 2*pi*0.5 = pi, 2*pi*1 = 2pi, 2*pi*2 = 4pi, 2*pi*3 = 6pi
    expected = np.array([math.pi, 2 * math.pi, 4 * math.pi, 6 * math.pi])
    np.testing.assert_allclose(_evaluate(2, RADII), expected, rtol=1e-12)


def test_dim_3_is_sphere_surface():
    # 4*pi*r^2: 4pi*0.25 = pi, 4pi*1 = 4pi, 4pi*4 = 16pi, 4pi*9 = 36pi
    expected = np.array([math.pi, 4 * math.pi, 16 * math.pi, 36 * math.pi])
    np.testing.assert_allclose(_evaluate(3, RADII), expected, rtol=1e-12)


def test_dim_4():
    # 2*pi^2*r^3: r^3 = 0.125, 1, 8, 27 -> pi^2 * (0.25, 2, 16, 54)
    expected = math.pi**2 * np.array([0.25, 2.0, 16.0, 54.0])
    np.testing.assert_allclose(_evaluate(4, RADII), expected, rtol=1e-12)


def test_dim_5():
    # (8*pi^2/3)*r^4: r^4 = 0.0625, 1, 16, 81
    # -> pi^2 * (1/6, 8/3, 128/3, 216)
    expected = math.pi**2 * np.array([1 / 6, 8 / 3, 128 / 3, 216.0])
    np.testing.assert_allclose(_evaluate(5, RADII), expected, rtol=1e-12)


def test_dim_6():
    # pi^3*r^5: r^5 = 1/32, 1, 32, 243
    expected = math.pi**3 * np.array([1 / 32, 1.0, 32.0, 243.0])
    np.testing.assert_allclose(_evaluate(6, RADII), expected, rtol=1e-12)


def test_dim_7():
    # (16*pi^3/15)*r^6: r^6 = 1/64, 1, 64, 729
    # -> pi^3 * (1/60, 16/15, 1024/15, 16*729/15 = 3888/5)
    expected = math.pi**3 * np.array([1 / 60, 16 / 15, 1024 / 15, 3888 / 5])
    np.testing.assert_allclose(_evaluate(7, RADII), expected, rtol=1e-12)


@pytest.mark.parametrize("dim", [8, 9, 10])
def test_higher_dims_match_general_surface_formula(dim):
    # surface of the (dim-1)-sphere: 2*pi^(dim/2) / Gamma(dim/2) * r^(dim-1)
    expected = 2 * math.pi ** (dim / 2) / math.gamma(dim / 2) * RADII ** (dim - 1)
    np.testing.assert_allclose(_evaluate(dim, RADII), expected, rtol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5])
def test_integrates_gaussian_over_whole_space(dim):
    # int_{R^dim} exp(-|x|^2) dx = (sqrt(pi))^dim = pi^(dim/2)
    r = np.linspace(0.0, 10.0, 200001)
    y = np.exp(-(r**2)) * _evaluate(dim, r)
    integral = np.sum((y[1:] + y[:-1]) * np.diff(r)) / 2
    assert integral == pytest.approx(math.pi ** (dim / 2), rel=1e-6)


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_preserves_shape_of_2d_radii(dim):
    r = np.array([[0.5, 1.0], [2.0, 3.0]])
    # 2*pi^(dim/2) / Gamma(dim/2) * r^(dim-1), elementwise
    expected = 2 * math.pi ** (dim / 2) / math.gamma(dim / 2) * r ** (dim - 1)
    result = np.asarray(rad_fac(dim, r))
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_does_not_modify_input():
    r = np.array([0.5, 1.0, 2.0])
    rad_fac(3, r)
    # the radii must be unchanged: 0.5, 1, 2
    np.testing.assert_array_equal(r, np.array([0.5, 1.0, 2.0]))
