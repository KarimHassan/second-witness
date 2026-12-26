import math

import numpy as np
import pytest

from gstools.tools.special import inc_gamma

RTOL = 1e-8
X = np.array([0.5, 1.0, 2.0])

# tabulated exponential integral E1(x) = Gamma(0, x) at x = 0.5, 1, 2
E1 = np.array([0.5597735947761608, 0.21938393439552029, 0.04890051070806112])


def check(result, expected, rtol=RTOL):
    np.testing.assert_allclose(result, expected, rtol=rtol, atol=0)


def erfc_sqrt(x):
    return np.array([math.erfc(math.sqrt(v)) for v in x])


def quad_gamma(s, x):
    # t = exp(v): Gamma(s, x) = int_{ln x}^{inf} exp(s*v - exp(v)) dv
    # the tail beyond t = 80 is negligible for the values used here
    nodes, weights = np.polynomial.legendre.leggauss(200)
    low, high = math.log(x), math.log(80.0)
    v = 0.5 * (high - low) * nodes + 0.5 * (high + low)
    return 0.5 * (high - low) * np.sum(weights * np.exp(s * v - np.exp(v)))


def test_s_one():
    # Gamma(1, x) = int_x^inf e^-t dt = e^-x
    check(inc_gamma(1.0, X), np.exp(-X))


def test_s_two():
    # Gamma(2, x) = (x + 1) e^-x
    check(inc_gamma(2.0, X), (X + 1) * np.exp(-X))


def test_s_three():
    # Gamma(3, x) = (x^2 + 2x + 2) e^-x
    check(inc_gamma(3.0, X), (X**2 + 2 * X + 2) * np.exp(-X))


def test_s_half():
    # Gamma(1/2, x) = sqrt(pi) erfc(sqrt(x))
    check(inc_gamma(0.5, X), math.sqrt(math.pi) * erfc_sqrt(X))


def test_s_three_halves():
    # Gamma(3/2, x) = 1/2 Gamma(1/2, x) + sqrt(x) e^-x
    expected = 0.5 * math.sqrt(math.pi) * erfc_sqrt(X) + np.sqrt(X) * np.exp(-X)
    check(inc_gamma(1.5, X), expected)


def test_s_zero():
    # Gamma(0, x) = E1(x)
    check(inc_gamma(0.0, X), E1)


def test_s_minus_one():
    # by parts: Gamma(-1, x) = e^-x / x - E1(x)
    check(inc_gamma(-1.0, X), np.exp(-X) / X - E1)


def test_s_minus_two():
    # Gamma(-2, x) = (e^-x / x^2 - Gamma(-1, x)) / 2
    gamma_m1 = np.exp(-X) / X - E1
    check(inc_gamma(-2.0, X), 0.5 * (np.exp(-X) / X**2 - gamma_m1))


def test_s_minus_half():
    # Gamma(-1/2, x) = 2 (x^-1/2 e^-x - sqrt(pi) erfc(sqrt(x)))
    expected = 2 * (np.exp(-X) / np.sqrt(X) - math.sqrt(math.pi) * erfc_sqrt(X))
    check(inc_gamma(-0.5, X), expected)


def test_s_minus_three_halves():
    # Gamma(-3/2, x) = 2/3 (x^-3/2 e^-x - Gamma(-1/2, x))
    gamma_mh = 2 * (np.exp(-X) / np.sqrt(X) - math.sqrt(math.pi) * erfc_sqrt(X))
    check(inc_gamma(-1.5, X), 2 / 3 * (X**-1.5 * np.exp(-X) - gamma_mh))


@pytest.mark.parametrize("s", [-2.5, -1.3, -0.7, 0.3, 0.9, 1.7, 2.5, 4.2])
def test_matches_defining_integral(s):
    x = np.array([0.2, 1.0, 3.0, 8.0])
    # expected: numerical quadrature of the documented integral
    expected = np.array([quad_gamma(s, v) for v in x])
    check(inc_gamma(s, x), expected)


@pytest.mark.parametrize("s", [0.5, 1.0, 2.5, 4.0])
def test_lower_limit_zero_gives_complete_gamma(s):
    # Gamma(s, 0) = Gamma(s) for s > 0
    check(inc_gamma(s, np.array([0.0])), [math.gamma(s)])


@pytest.mark.parametrize("s", [-1.5, -1.0, 0.0, 0.5, 2.0])
def test_recurrence(s):
    x = np.array([0.3, 1.5, 4.0])
    # by parts: Gamma(s + 1, x) = s Gamma(s, x) + x^s e^-x
    expected = s * inc_gamma(s, x) + x**s * np.exp(-x)
    check(inc_gamma(s + 1, x), expected)


def test_large_argument():
    x = np.array([30.0, 50.0])
    # Gamma(2, x) = (x + 1) e^-x
    check(inc_gamma(2.0, x), (x + 1) * np.exp(-x))


def test_preserves_shape():
    x = np.array([[0.5, 1.0], [2.0, 3.0]])
    result = inc_gamma(1.0, x)
    assert np.shape(result) == x.shape
    # Gamma(1, x) = e^-x
    check(result, np.exp(-x))


# LOOKS WRONG: `s` is described as the "exponent in the integral", I would expect "shape parameter s, where the exponent of t is s-1", because the integrand is t^(s-1).
# LOOKS WRONG: the docstring with LaTeX is not a raw string, I would expect r"""...""", because `\r` in `{\rm d}` becomes a carriage return and `\G` and `\i` are invalid escapes.
