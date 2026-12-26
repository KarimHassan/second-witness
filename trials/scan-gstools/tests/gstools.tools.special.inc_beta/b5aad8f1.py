import math

import numpy as np
import pytest

from gstools.tools.special import inc_beta

X = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
RTOL = 1e-10


def complete_beta(a, b):
    # B(a, b) = Gamma(a) * Gamma(b) / Gamma(a + b), the integral up to x = 1
    return math.gamma(a) * math.gamma(b) / math.gamma(a + b)


def quadrature(a, b, x):
    # Substituting t = u**(1/a) gives
    # B(a, b; x) = (1/a) * int_0^(x**a) (1 - u**(1/a))**(b - 1) du
    # which has no singularity at 0 and is evaluated by Gauss-Legendre.
    nodes, weights = np.polynomial.legendre.leggauss(200)
    upper = x**a
    u = 0.5 * upper * (nodes + 1.0)
    integrand = (1.0 - u ** (1.0 / a)) ** (b - 1.0)
    return 0.5 * upper * np.sum(weights * integrand) / a


def test_uniform_integrand_returns_x():
    # a=1, b=1: int_0^x 1 dt = x
    np.testing.assert_allclose(inc_beta(1.0, 1.0, X), X, rtol=RTOL)


def test_a2_b1():
    # int_0^x t dt = x**2 / 2
    np.testing.assert_allclose(inc_beta(2.0, 1.0, X), X**2 / 2, rtol=RTOL)


def test_a1_b2():
    # int_0^x (1 - t) dt = x - x**2 / 2
    np.testing.assert_allclose(inc_beta(1.0, 2.0, X), X - X**2 / 2, rtol=RTOL)


def test_a3_b2():
    # int_0^x (t**2 - t**3) dt = x**3 / 3 - x**4 / 4
    expected = X**3 / 3 - X**4 / 4
    np.testing.assert_allclose(inc_beta(3.0, 2.0, X), expected, rtol=RTOL)


def test_result_is_not_regularized():
    # a=2, b=2, x=0.5: 0.5**2/2 - 0.5**3/3 = 1/8 - 1/24 = 1/12
    # (the regularized value would be 0.5)
    result = inc_beta(2.0, 2.0, np.array([0.5]))
    np.testing.assert_allclose(result, [1.0 / 12.0], rtol=RTOL)


def test_singularity_at_zero():
    # int_0^x t**-0.5 dt = 2 * sqrt(x)
    np.testing.assert_allclose(
        inc_beta(0.5, 1.0, X), 2 * np.sqrt(X), rtol=RTOL
    )


def test_singularity_at_one():
    # int_0^x (1 - t)**-0.5 dt = 2 * (1 - sqrt(1 - x))
    expected = 2 * (1 - np.sqrt(1 - X))
    np.testing.assert_allclose(inc_beta(1.0, 0.5, X), expected, rtol=RTOL)


def test_arcsine_case():
    # int_0^x t**-0.5 * (1 - t)**-0.5 dt = 2 * arcsin(sqrt(x))
    expected = 2 * np.arcsin(np.sqrt(X))
    np.testing.assert_allclose(inc_beta(0.5, 0.5, X), expected, rtol=RTOL)


@pytest.mark.parametrize(
    "a, b", [(0.3, 2.5), (1.7, 3.2), (2.5, 0.7), (4.5, 6.0)]
)
def test_matches_numerical_integration(a, b):
    # expected values: the defining integral, evaluated by quadrature
    x = np.array([0.05, 0.2, 0.4, 0.6])
    expected = np.array([quadrature(a, b, xi) for xi in x])
    np.testing.assert_allclose(inc_beta(a, b, x), expected, rtol=1e-8)


@pytest.mark.parametrize(
    "a, b", [(1.0, 1.0), (2.0, 3.0), (0.5, 0.5), (2.5, 1.5)]
)
def test_upper_limit_one_gives_complete_beta(a, b):
    # int_0^1 = Gamma(a) * Gamma(b) / Gamma(a + b)
    result = inc_beta(a, b, np.array([1.0]))
    np.testing.assert_allclose(result, [complete_beta(a, b)], rtol=RTOL)


@pytest.mark.parametrize("a, b", [(1.0, 1.0), (2.0, 3.0), (0.5, 2.5)])
def test_lower_limit_zero_gives_zero(a, b):
    # int_0^0 = 0
    result = inc_beta(a, b, np.array([0.0]))
    np.testing.assert_allclose(result, [0.0], atol=1e-14)


@pytest.mark.parametrize("a, b", [(0.4, 1.8), (2.0, 5.0), (3.5, 0.6)])
def test_reflection_identity(a, b):
    # substituting t -> 1 - t: B(a, b; x) + B(b, a; 1 - x) = B(a, b)
    total = inc_beta(a, b, X) + inc_beta(b, a, 1 - X)
    expected = np.full(X.shape, complete_beta(a, b))
    np.testing.assert_allclose(total, expected, rtol=RTOL)


def test_zero_second_exponent_below_one():
    # a=2, b=0: int_0^x t / (1 - t) dt = -x - log(1 - x)
    expected = -X - np.log1p(-X)
    np.testing.assert_allclose(inc_beta(2.0, 0.0, X), expected, rtol=1e-8)


def test_negative_second_exponent_below_one():
    # a=1, b=-1: int_0^x (1 - t)**-2 dt = 1 / (1 - x) - 1 = x / (1 - x)
    expected = X / (1 - X)
    np.testing.assert_allclose(inc_beta(1.0, -1.0, X), expected, rtol=1e-8)


def test_array_shape_is_preserved():
    x = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    result = inc_beta(2.0, 1.0, x)
    assert np.shape(result) == x.shape
    # int_0^x t dt = x**2 / 2
    np.testing.assert_allclose(result, x**2 / 2, rtol=RTOL)


def test_input_is_not_modified():
    x = X.copy()
    inc_beta(2.0, 3.0, x)
    np.testing.assert_array_equal(x, X)


# NOT SETTLED: The integral diverges at t = 0 for a <= 0 and x > 0, so should the function return inf or nan there, raise, or use an analytic continuation?
