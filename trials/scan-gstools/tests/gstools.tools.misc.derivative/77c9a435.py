import numpy as np
import pytest

from gstools.tools.misc import derivative


def square(v):
    return v**2


def test_central_exact_for_quadratic():
    x = np.array([-2.0, 0.0, 1.5, 3.0])
    result = derivative(square, x, dx=0.5, order=2)
    # d/dx x^2 = 2x -> [-4, 0, 3, 6]; a central difference is exact for quadratics
    np.testing.assert_allclose(result, [-4.0, 0.0, 3.0, 6.0], rtol=0, atol=1e-12)


def test_forward_difference_of_quadratic():
    x = np.array([-2.0, 0.0, 1.5, 3.0])
    result = derivative(square, x, dx=0.5, order=1)
    # ((x+0.5)^2 - x^2) / 0.5 = 2x + 0.5 -> [-3.5, 0.5, 3.5, 6.5]
    np.testing.assert_allclose(result, [-3.5, 0.5, 3.5, 6.5], rtol=0, atol=1e-12)


def test_forward_difference_of_cubic():
    x = np.array([1.0, 2.0])
    result = derivative(lambda v: v**3, x, dx=0.5, order=1)
    # x=1: (1.5^3 - 1^3)/0.5 = (3.375 - 1)/0.5 = 4.75
    # x=2: (2.5^3 - 2^3)/0.5 = (15.625 - 8)/0.5 = 15.25
    np.testing.assert_allclose(result, [4.75, 15.25], rtol=0, atol=1e-12)


def test_default_order_is_central():
    x = np.array([1.0, 3.0])
    result = derivative(square, x, dx=0.5)
    # central: 2x -> [2, 6] (forward would give [2.5, 6.5])
    np.testing.assert_allclose(result, [2.0, 6.0], rtol=0, atol=1e-12)


def test_default_step_size_with_forward_difference():
    x = np.array([1.0])
    result = derivative(square, x, order=1)
    # 2x + dx = 2*1 + 1e-6 = 2.000001
    np.testing.assert_allclose(result, [2.000001], rtol=0, atol=1e-8)


def test_default_arguments_on_sine():
    x = np.array([0.0, 0.5, 1.0, 2.0])
    result = derivative(np.sin, x)
    # d/dx sin(x) = cos(x); truncation error is of order dx^2 = 1e-12
    np.testing.assert_allclose(result, np.cos(x), rtol=0, atol=1e-8)


@pytest.mark.parametrize("order", [1, 2])
def test_linear_function_has_constant_slope(order):
    x = np.array([-4.0, 0.0, 2.0])
    result = derivative(lambda v: 3.0 * v - 7.0, x, dx=0.25, order=order)
    # slope of 3x - 7 is 3 at every point
    np.testing.assert_allclose(result, [3.0, 3.0, 3.0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_constant_function_has_zero_derivative(order):
    x = np.array([-1.0, 0.0, 5.0])
    result = derivative(lambda v: np.full_like(v, 4.0), x, dx=0.5, order=order)
    # (4 - 4) / step = 0
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("order, expected_ratio", [(1, 2.0), (2, 4.0)])
def test_error_converges_with_stated_order(order, expected_ratio):
    x = np.array([0.0, 1.0])
    exact = np.exp(x)
    error_coarse = np.abs(derivative(np.exp, x, dx=0.02, order=order) - exact)
    error_fine = np.abs(derivative(np.exp, x, dx=0.01, order=order) - exact)
    # error ~ dx^order, so halving dx divides it by 2^1 = 2 or 2^2 = 4
    np.testing.assert_allclose(
        error_coarse / error_fine, expected_ratio, rtol=0.02
    )


@pytest.mark.parametrize("order", [1, 2])
def test_scalar_input(order):
    result = derivative(np.sin, 1.0, order=order)
    # cos(1) = 0.5403023...; forward error is about dx*sin(1)/2 = 4.2e-7
    np.testing.assert_allclose(result, np.cos(1.0), rtol=0, atol=1e-6)


def test_list_input_is_array_like():
    result = derivative(square, [1.0, 2.0, 3.0], dx=0.5)
    # 2x -> [2, 4, 6]
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [2.0, 4.0, 6.0], rtol=0, atol=1e-12)


def test_integer_array_input():
    result = derivative(square, np.array([1, 2, 3]), dx=0.5, order=1)
    # 2x + 0.5 -> [2.5, 4.5, 6.5]
    np.testing.assert_allclose(result, [2.5, 4.5, 6.5], rtol=0, atol=1e-12)


def test_multidimensional_shape_is_preserved():
    x = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    result = derivative(square, x, dx=0.5)
    # 2x -> [[0, 2, 4], [6, 8, 10]]
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(
        result, [[0.0, 2.0, 4.0], [6.0, 8.0, 10.0]], rtol=0, atol=1e-12
    )


def test_input_array_is_not_modified():
    x = np.array([1.0, 2.0])
    derivative(square, x, dx=0.5)
    # x must keep its original values
    np.testing.assert_array_equal(x, [1.0, 2.0])


# LOOKS WRONG: the summary says "Central difference formula", I would expect "Finite difference formula", because order=1 is documented as a forward difference.

# NOT SETTLED: for order=2, is the central difference (f(x+dx) - f(x-dx)) / (2 dx) or (f(x+dx/2) - f(x-dx/2)) / dx, that is, is dx the half-width or the full width of the stencil?
