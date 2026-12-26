import math

import numpy as np
import pytest

from gstools.tools.special import tplstable_cor

# rho(r) = (2H/alpha) * E_s(x), with s = 1 + 2H/alpha, x = (r/len_scale)**alpha
# E_s(x) = int_1^inf exp(-x t) t**(-s) dt (generalized exponential integral)
# Recurrence: E_{s+1}(x) = (exp(-x) - x E_s(x)) / s

RTOL = 1e-8
ATOL = 1e-12


def reference(r, len_scale, hurst, alpha):
    """Evaluate the documented formula by Gauss-Legendre quadrature.

    With t = exp(u): E_s(x) = int_0^inf exp(-x exp(u) - (s - 1) u) du.
    The integrand is negligible beyond u = log(1 + 50 / x).
    """
    x = (r / len_scale) ** alpha
    order = 2.0 * hurst / alpha  # order = s - 1
    upper = math.log1p(50.0 / x)
    nodes, weights = np.polynomial.legendre.leggauss(400)
    u = 0.5 * upper * (nodes + 1.0)
    integrand = np.exp(-x * np.exp(u) - order * u)
    return order * 0.5 * upper * np.sum(weights * integrand)


def test_order_one_exponential_shape():
    # H=0.5, alpha=1 -> 2H/alpha=1, rho = E_2(x) = exp(-x) - x E_1(x), x = r/2
    r = np.array([1.0, 2.0, 4.0])
    expected = np.array(
        [
            # x=0.5: 0.6065306597126334 - 0.5 * 0.5597735947761607
            0.32664386232455305,
            # x=1: 0.36787944117144233 - 1 * 0.21938393439552027
            0.14849550677592206,
            # x=2: 0.1353352832366127 - 2 * 0.04890051070806112
            0.03753426182049046,
        ]
    )
    result = tplstable_cor(r, 2.0, 0.5, 1.0)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


def test_order_two():
    # H=0.5, alpha=0.5 -> 2H/alpha=2, rho = 2 E_3(x) = exp(-x) - x E_2(x)
    # x = (r/1)**0.5
    r = np.array([0.25, 1.0, 4.0])
    expected = np.array(
        [
            # x=0.5: 0.6065306597126334 - 0.5 * 0.32664386232455305
            0.44320872855035686,
            # x=1: 0.36787944117144233 - 1 * 0.14849550677592206
            0.21938393439552027,
            # x=2: 0.1353352832366127 - 2 * 0.03753426182049046
            0.06026675959563178,
        ]
    )
    result = tplstable_cor(r, 1.0, 0.5, 0.5)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("hurst, alpha", [(0.25, 1.0), (0.5, 2.0)])
def test_order_one_half(hurst, alpha):
    # 2H/alpha=0.5, E_{1/2}(x) = sqrt(pi/x) erfc(sqrt(x))
    # rho = 0.5 E_{3/2}(x) = exp(-x) - sqrt(pi x) erfc(sqrt(x))
    len_scale = 3.0
    x = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    r = len_scale * x ** (1.0 / alpha)
    expected = np.array(
        [
            math.exp(-v) - math.sqrt(math.pi * v) * math.erfc(math.sqrt(v))
            for v in x
        ]
    )
    result = tplstable_cor(r, len_scale, hurst, alpha)
    np.testing.assert_allclose(result, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "hurst, alpha",
    [(0.1, 0.5), (0.2, 1.5), (0.5, 1.5), (0.7, 1.0), (0.9, 2.0), (0.8, 0.4)],
)
def test_general_parameters_match_integral_definition(hurst, alpha):
    len_scale = 2.5
    r = np.array([0.05, 0.5, 1.0, 2.5, 4.0, 7.5])
    # expected = (2H/alpha) * int_1^inf exp(-x t) t**(-1-2H/alpha) dt
    expected = np.array([reference(v, len_scale, hurst, alpha) for v in r])
    result = tplstable_cor(r, len_scale, hurst, alpha)
    np.testing.assert_allclose(result, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "hurst, alpha", [(0.1, 2.0), (0.5, 1.0), (0.5, 1.5), (0.9, 0.5)]
)
def test_unity_at_origin(hurst, alpha):
    # E_s(0) = 1/(s-1) = alpha/(2H), so rho(0) = (2H/alpha) * alpha/(2H) = 1
    result = tplstable_cor(np.array([0.0]), 2.0, hurst, alpha)
    np.testing.assert_allclose(result, [1.0], rtol=RTOL)


def test_depends_only_on_ratio_of_r_and_len_scale():
    # x = (r/len_scale)**alpha is unchanged if both are multiplied by 10
    r = np.array([0.1, 1.0, 3.0])
    first = tplstable_cor(r, 1.5, 0.3, 1.2)
    second = tplstable_cor(10.0 * r, 15.0, 0.3, 1.2)
    np.testing.assert_allclose(first, second, rtol=RTOL)


def test_decreasing_and_bounded():
    # E_s(x) is positive and strictly decreasing in x, with maximum at x=0
    r = np.linspace(0.01, 5.0, 100)
    result = tplstable_cor(r, 1.0, 0.4, 1.3)
    assert np.all(result > 0.0)
    assert np.all(result < 1.0)
    assert np.all(np.diff(result) < 0.0)


def test_output_shape_matches_input():
    r = np.array([[0.0, 0.5, 1.0], [1.5, 2.0, 2.5]])
    result = tplstable_cor(r, 1.0, 0.5, 1.5)
    assert np.shape(result) == (2, 3)


# LOOKS WRONG: `alpha` is documented as ":class:`float`, optional", I would expect it to be listed as required (or to have a stated default), because the signature `tplstable_cor(r, len_scale, hurst, alpha)` gives it no default.
