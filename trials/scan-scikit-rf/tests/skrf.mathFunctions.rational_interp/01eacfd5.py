import numpy as np
import pytest

from skrf.mathFunctions import rational_interp


X3 = np.array([0.0, 1.0, 3.0])
Y3 = np.array([1.0, 2.0, 5.0])


def test_returns_callable():
    assert callable(rational_interp(X3, Y3, d=1))


@pytest.mark.parametrize("d", [0, 1, 2, 3, 4])
def test_returns_data_at_nodes(d):
    x = np.array([-2.0, -1.2, 0.0, 0.5, 1.7, 3.0, 4.1])
    y = np.array([3.0, -1.0, 2.0, 7.0, 0.0, -4.0, 1.0])
    f = rational_interp(x, y, d=d)
    # at an original point the distance is 0 < epsilon, so y is returned
    np.testing.assert_allclose(f(x), y, rtol=0, atol=1e-12)


def test_d0_hand_computed():
    # d=0 weights: (+1, -1, +1); at t=2, 1/(t-x) = (1/2, 1, -1)
    # numerator = 1*1/2 - 2*1 + 5*(-1) = -13/2
    # denominator = 1/2 - 1 - 1 = -3/2
    # value = 13/3
    f = rational_interp(X3, Y3, d=0)
    np.testing.assert_allclose(f(np.array([2.0])), [13 / 3], rtol=1e-12)


def test_d1_uniform_nodes_hand_computed():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    # d=1 weights: (-1, 2, -2, 1); at t=0.5, w/(t-x) = (-2, -4, 4/3, -2/5)
    # numerator = -4 - 2/5 = -22/5
    # denominator = -2 - 4 + 4/3 - 2/5 = -76/15
    # value = (22/5)/(76/15) = 33/38
    f = rational_interp(x, y, d=1)
    np.testing.assert_allclose(f(np.array([0.5])), [33 / 38], rtol=1e-12)


def test_d1_nonuniform_nodes_hand_computed():
    y = np.array([1.0, 2.0, 7.0])
    # w0 = 1/(0-1) = -1
    # w1 = 1/(1-0) - 1/(1-3) = 3/2
    # w2 = -1/(3-1) = -1/2
    # at t=2, w/(t-x) = (-1/2, 3/2, 1/2)
    # numerator = -1/2 + 3 + 7/2 = 6; denominator = 3/2; value = 4
    f = rational_interp(X3, y, d=1)
    np.testing.assert_allclose(f(np.array([2.0])), [4.0], rtol=1e-12)


def test_d_equal_to_n_is_polynomial_interpolation():
    x = np.array([0.0, 1.0, 2.0, 4.0])
    y = np.array([1.0, 0.0, 0.0, 0.0])
    # Lagrange basis L0(3) = (3-1)(3-2)(3-4) / ((0-1)(0-2)(0-4))
    #                      = -2 / -8 = 0.25
    f = rational_interp(x, y, d=3)
    np.testing.assert_allclose(f(np.array([3.0])), [0.25], rtol=1e-12)


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_reproduces_polynomials_up_to_degree_d(d):
    x = np.array([-2.0, -1.3, -0.4, 0.1, 0.9, 1.6, 2.0, 2.7])
    xi = np.array([-1.7, -0.8, 0.45, 1.2, 2.35])
    # Floater-Hormann reproduces p(t) = 1 + t + ... + t^d exactly
    coeffs = np.ones(d + 1)
    f = rational_interp(x, np.polyval(coeffs, x), d=d)
    np.testing.assert_allclose(f(xi), np.polyval(coeffs, xi), rtol=1e-10, atol=1e-10)


def test_default_d_reproduces_quartic():
    x = np.linspace(-2.0, 2.0, 9)
    xi = np.array([-1.75, -0.3, 0.8, 1.9])
    # default d=4, so t^4 - 2t + 3 is reproduced
    f = rational_interp(x, x**4 - 2 * x + 3)
    np.testing.assert_allclose(f(xi), xi**4 - 2 * xi + 3, rtol=1e-10)


def test_complex_values():
    x = np.linspace(0.0, 1.0, 6)
    xi = np.array([0.13, 0.51, 0.97])
    # linear data is reproduced for d >= 1: (2+1j)*t + (1-3j)
    f = rational_interp(x, (2 + 1j) * x + (1 - 3j), d=2)
    np.testing.assert_allclose(f(xi), (2 + 1j) * xi + (1 - 3j), rtol=1e-12)


def test_2d_values_interpolated_along_axis_0():
    x = np.linspace(0.0, 3.0, 7)
    xi = np.array([0.2, 1.1, 2.9])
    y = np.column_stack([2 * x + 1, x**2])
    # d=2 reproduces both columns: 2t+1 and t^2
    expected = np.column_stack([2 * xi + 1, xi**2])
    result = rational_interp(x, y, d=2, axis=0)(xi)
    assert result.shape == (3, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_unsorted_input_is_sorted():
    x = np.array([3.0, 0.0, 1.0])
    y = np.array([5.0, 1.0, 2.0])
    # same data as the d=0 hand computation, so value = 13/3
    f = rational_interp(x, y, d=0, assume_sorted=False)
    np.testing.assert_allclose(f(np.array([2.0])), [13 / 3], rtol=1e-12)


def test_assume_sorted_with_sorted_input():
    # d=0 hand computation: value = 13/3
    f = rational_interp(X3, Y3, d=0, assume_sorted=True)
    np.testing.assert_allclose(f(np.array([2.0])), [13 / 3], rtol=1e-12)


@pytest.mark.parametrize("offset", [-1e-12, 1e-12])
def test_within_default_epsilon_returns_node_value(offset):
    y = 1e6 * Y3
    f = rational_interp(X3, y, d=1)
    # |offset| = 1e-12 < 1e-9, so the node value 2e6 is returned
    np.testing.assert_array_equal(f(np.array([1.0 + offset])), [2e6])


@pytest.mark.parametrize("offset", [-0.05, 0.05])
def test_within_custom_epsilon_returns_node_value(offset):
    f = rational_interp(X3, Y3, d=1, epsilon=0.1)
    # |offset| = 0.05 < 0.1, so the node value 2 is returned
    np.testing.assert_allclose(f(np.array([1.0 + offset])), [2.0], rtol=0, atol=1e-14)


def test_outside_epsilon_is_interpolated():
    y = np.array([1.0, 3.0, 7.0])
    f = rational_interp(X3, y, d=1)
    # data lie on 2t+1; at t=1.001 the value is 3.002, not the node value 3
    np.testing.assert_allclose(f(np.array([1.001])), [3.002], rtol=1e-10)


@pytest.mark.parametrize("axis", [1, -1])
def test_nonzero_axis_not_implemented(axis):
    y = np.column_stack([Y3, Y3, Y3])
    with pytest.raises(NotImplementedError):
        rational_interp(X3, y, d=1, axis=axis)(np.array([0.5]))


# LOOKS WRONG: "rational polynomials of degree d" and "order of the polynomial", I would expect "degree of the local polynomials being blended", because in Floater-Hormann d is not the degree of the rational interpolant.

# NOT SETTLED: the default d=4 with fewer than five points can mean reducing d or rejecting the input; which should happen?
