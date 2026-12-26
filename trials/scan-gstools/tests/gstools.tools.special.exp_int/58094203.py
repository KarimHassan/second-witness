import math

import numpy as np
import pytest

from gstools.tools.special import exp_int

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(600)


def _by_quadrature(s, x):
    """Evaluate the documented integral numerically, for x > 0.

    With t = exp(u): E_s(x) = int_0^inf exp(-x*exp(u) + (1-s)*u) du.
    The upper limit is cut where x*t = 800, where the integrand is negligible
    for the moderate values of s used here.
    """
    upper = math.log(800.0 / x)
    u = 0.5 * upper * (_NODES + 1.0)
    w = 0.5 * upper * _WEIGHTS
    return float(np.sum(w * np.exp(-x * np.exp(u) + (1.0 - s) * u)))


X = np.array([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])


def test_order_zero_closed_form():
    # E_0(x) = int_1^inf exp(-x t) dt = exp(-x) / x
    expected = np.exp(-X) / X
    np.testing.assert_allclose(exp_int(0, X), expected, rtol=1e-10)


def test_order_minus_one_closed_form():
    # E_-1(x) = int_1^inf t exp(-x t) dt = exp(-x) (x + 1) / x^2
    expected = np.exp(-X) * (X + 1) / X**2
    np.testing.assert_allclose(exp_int(-1, X), expected, rtol=1e-10)


def test_order_minus_two_closed_form():
    # E_-2(x) = int_1^inf t^2 exp(-x t) dt = exp(-x) (x^2 + 2x + 2) / x^3
    expected = np.exp(-X) * (X**2 + 2 * X + 2) / X**3
    np.testing.assert_allclose(exp_int(-2, X), expected, rtol=1e-10)


def test_order_one_reference_values():
    # E_1(x) = -gamma - ln(x) + sum_k (-1)^(k+1) x^k / (k k!)
    x = np.array([0.5, 1.0, 2.0, 10.0])
    expected = np.array(
        [
            0.5597735947761607,  # series at x = 0.5
            0.21938393439552026,  # series at x = 1
            0.04890051070806112,  # series at x = 2
            4.156968929685325e-06,  # asymptotic region, x = 10
        ]
    )
    np.testing.assert_allclose(exp_int(1, x), expected, rtol=1e-9)


def test_order_two_from_order_one():
    # integration by parts: E_2(1) = e^-1 - 1 * E_1(1)
    # = 0.36787944117144233 - 0.21938393439552026 = 0.14849550677592207
    np.testing.assert_allclose(
        exp_int(2, np.array([1.0])), [0.14849550677592207], rtol=1e-9
    )


def test_order_three_from_order_two():
    # E_3(1) = (e^-1 - E_2(1)) / 2
    # = (0.36787944117144233 - 0.14849550677592207) / 2 = 0.10969196719776013
    np.testing.assert_allclose(
        exp_int(3, np.array([1.0])), [0.10969196719776013], rtol=1e-9
    )


def test_order_one_half_erfc():
    # t = v^2 / x gives E_1/2(x) = sqrt(pi / x) * erfc(sqrt(x))
    expected = [math.sqrt(math.pi / v) * math.erfc(math.sqrt(v)) for v in X]
    np.testing.assert_allclose(exp_int(0.5, X), expected, rtol=1e-9)


def test_order_three_halves_erfc():
    # s E_{s+1} = e^-x - x E_s with s = 1/2:
    # E_3/2(x) = 2 (e^-x - x E_1/2(x))
    x = np.array([0.1, 0.5, 1.0, 2.0])
    expected = [
        2 * (math.exp(-v) - math.sqrt(math.pi * v) * math.erfc(math.sqrt(v)))
        for v in x
    ]
    np.testing.assert_allclose(exp_int(1.5, x), expected, rtol=1e-9)


def test_order_minus_one_half_erfc():
    # s E_{s+1} = e^-x - x E_s with s = -1/2:
    # E_-1/2(x) = (e^-x + E_1/2(x) / 2) / x
    expected = [
        (math.exp(-v) + 0.5 * math.sqrt(math.pi / v) * math.erfc(math.sqrt(v)))
        / v
        for v in X
    ]
    np.testing.assert_allclose(exp_int(-0.5, X), expected, rtol=1e-9)


@pytest.mark.parametrize(
    "s", [-10.5, -3.7, -1.5, 0.3, 0.9, 1.7, 2.5, 4.0, 7.3, 20.0]
)
def test_matches_defining_integral(s):
    expected = [_by_quadrature(s, v) for v in X]
    np.testing.assert_allclose(exp_int(s, X), expected, rtol=1e-8)


@pytest.mark.parametrize("s", [-5.5, -1.0, 0.5, 1.0, 2.0, 3.3])
def test_recurrence_relation(s):
    # integration by parts: s E_{s+1}(x) + x E_s(x) = e^-x
    lhs = s * exp_int(s + 1, X) + X * exp_int(s, X)
    np.testing.assert_allclose(lhs, np.exp(-X), rtol=1e-8)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("delta", [-1e-10, 1e-10])
def test_continuous_near_integer_order(n, delta):
    # |dE_s/ds| <= E_s * ln(t) weighting, so a shift of 1e-10 in s
    # changes the value by a relative amount far below 1e-7
    x = np.array([0.5, 1.0, 2.0])
    expected = [_by_quadrature(n, v) for v in x]
    np.testing.assert_allclose(exp_int(n + delta, x), expected, rtol=1e-7)


def test_large_negative_integer_order():
    # E_-n(1) = n! e^-1 sum_{k<=n} 1/k!; for n = 99 the sum equals e to
    # double precision, so E_-99(1) = 99!
    expected = float(math.factorial(99))
    np.testing.assert_allclose(
        exp_int(-99, np.array([1.0])), [expected], rtol=1e-9
    )


def test_large_negative_non_integer_order():
    # E_s(1) = Gamma(1 - s) - int_0^1 t^-s e^-t dt; for s = -50.5 the second
    # term is below 1/51.5 and negligible against Gamma(51.5) ~ 1e65
    expected = math.gamma(51.5)
    np.testing.assert_allclose(
        exp_int(-50.5, np.array([1.0])), [expected], rtol=1e-9
    )


@pytest.mark.parametrize("s", [1.5, 2.0, 3.0, 5.5])
def test_value_at_zero_for_order_above_one(s):
    # E_s(0) = int_1^inf t^-s dt = 1 / (s - 1)
    np.testing.assert_allclose(
        exp_int(s, np.array([0.0])), [1.0 / (s - 1.0)], rtol=1e-10
    )


@pytest.mark.parametrize("s", [0.0, 0.5, 1.0])
def test_diverges_at_zero_for_order_up_to_one(s):
    # int_1^inf t^-s dt = +inf for s <= 1
    assert np.all(np.isposinf(exp_int(s, np.array([0.0]))))


@pytest.mark.parametrize("s", [0.5, 1.0, 2.5, 10.0])
def test_large_argument_bounds(s):
    # for s > 0: e^-x / (x + s) <= E_s(x) <= e^-x / (x + s - 1)
    x = np.array([30.0, 50.0, 100.0, 500.0])
    result = exp_int(s, x)
    assert np.all(result >= np.exp(-x) / (x + s) * (1 - 1e-10))
    assert np.all(result <= np.exp(-x) / (x + s - 1) * (1 + 1e-10))


def test_preserves_array_shape():
    x = np.array([[0.5, 1.0, 2.0], [3.0, 4.0, 5.0]])
    result = exp_int(0, x)
    assert result.shape == x.shape
    # E_0(x) = e^-x / x
    np.testing.assert_allclose(result, np.exp(-x) / x, rtol=1e-10)


def test_does_not_modify_input():
    x = np.array([0.0, 0.5, 1.0, 50.0])
    original = x.copy()
    exp_int(1.5, x)
    np.testing.assert_array_equal(x, original)
