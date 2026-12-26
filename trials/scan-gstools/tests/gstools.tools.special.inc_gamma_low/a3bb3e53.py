import math

import numpy as np
import pytest

from gstools.tools.special import inc_gamma_low

RTOL = 1e-10


def series(s, x):
    # gamma(s, x) = x^s e^-x sum_{k>=0} x^k / (s (s+1) ... (s+k))
    # obtained from the defining integral by repeated integration by parts
    term = 1.0 / s
    total = term
    for k in range(1, 500):
        term *= x / (s + k)
        total += term
    return x**s * math.exp(-x) * total


def test_s_one():
    x = np.array([0.5, 1.0, 3.0])
    expected = np.array(
        [
            0.3934693402873666,  # 1 - e^-0.5 = 1 - 0.6065306597
            0.6321205588285577,  # 1 - e^-1 = 1 - 0.3678794412
            0.950212931632136,  # 1 - e^-3 = 1 - 0.0497870684
        ]
    )
    np.testing.assert_allclose(inc_gamma_low(1.0, x), expected, rtol=RTOL)


def test_s_two():
    x = np.array([0.5, 1.0, 3.0])
    expected = np.array(
        [
            1.0 - 1.5 * math.exp(-0.5),  # 1 - 1.5*0.6065306597 = 0.0902040104
            1.0 - 2.0 * math.exp(-1.0),  # 1 - 2*0.3678794412 = 0.2642411177
            1.0 - 4.0 * math.exp(-3.0),  # 1 - 4*0.0497870684 = 0.8008517265
        ]
    )
    np.testing.assert_allclose(inc_gamma_low(2.0, x), expected, rtol=RTOL)


def test_s_three():
    x = np.array([1.0, 3.0])
    expected = np.array(
        [
            2.0 - 5.0 * math.exp(-1.0),  # 2 - (1+2+2)*e^-1 = 0.1606027941
            2.0 - 17.0 * math.exp(-3.0),  # 2 - (9+6+2)*e^-3 = 1.1536198377
        ]
    )
    np.testing.assert_allclose(inc_gamma_low(3.0, x), expected, rtol=RTOL)


def test_s_one_half():
    x = np.array([0.25, 1.0, 4.0])
    expected = np.array(
        [
            math.sqrt(math.pi) * math.erf(0.5),  # 1.7724539*0.5204999 = 0.922562
            math.sqrt(math.pi) * math.erf(1.0),  # 1.7724539*0.8427008 = 1.493648
            math.sqrt(math.pi) * math.erf(2.0),  # 1.7724539*0.9953223 = 1.764163
        ]
    )
    np.testing.assert_allclose(inc_gamma_low(0.5, x), expected, rtol=RTOL)


def test_s_three_halves():
    # gamma(3/2, 1) = 0.5*gamma(1/2, 1) - 1^0.5 * e^-1
    #               = 0.5*1.4936483 - 0.3678794 = 0.3789447
    expected = 0.5 * math.sqrt(math.pi) * math.erf(1.0) - math.exp(-1.0)
    result = inc_gamma_low(1.5, np.array([1.0]))
    np.testing.assert_allclose(result, [expected], rtol=RTOL)


@pytest.mark.parametrize("s", [0.1, 0.3, 0.75, 1.0, 2.5, 4.2, 7.0])
def test_matches_series_of_integral(s):
    x = np.array([0.01, 0.3, 1.0, 2.5, 6.0, 12.0])
    # each value is x^s e^-x sum_k x^k / (s ... (s+k)), see series()
    expected = np.array([series(s, v) for v in x])
    np.testing.assert_allclose(inc_gamma_low(s, x), expected, rtol=RTOL)


@pytest.mark.parametrize("s", [0.5, 1.0, 2.0, 3.5])
def test_small_x(s):
    x = np.array([1e-8, 1e-5])
    # leading terms of the integral: x^s/s - x^(s+1)/(s+1) + x^(s+2)/(2(s+2))
    expected = x**s / s - x ** (s + 1) / (s + 1) + x ** (s + 2) / (2 * (s + 2))
    np.testing.assert_allclose(inc_gamma_low(s, x), expected, rtol=RTOL)


@pytest.mark.parametrize("s", [0.5, 1.0, 2.5, 5.0])
def test_large_x_tends_to_complete_gamma(s):
    x = np.array([100.0, 500.0])
    # the tail beyond x = 100 is about x^(s-1) e^-x < 1e-35, so gamma(s, x) = Gamma(s)
    expected = np.full(x.shape, math.gamma(s))
    np.testing.assert_allclose(inc_gamma_low(s, x), expected, rtol=RTOL)


@pytest.mark.parametrize("s", [0.5, 1.0, 2.5])
def test_zero_upper_limit(s):
    # integral from 0 to 0 = 0
    result = inc_gamma_low(s, np.array([0.0]))
    np.testing.assert_allclose(result, [0.0], rtol=0, atol=1e-14)


@pytest.mark.parametrize("s", [0.4, 1.3, 3.7])
def test_recurrence(s):
    x = np.array([0.2, 1.0, 5.0])
    # integration by parts: gamma(s+1, x) = s*gamma(s, x) - x^s e^-x
    expected = s * inc_gamma_low(s, x) - x**s * np.exp(-x)
    np.testing.assert_allclose(inc_gamma_low(s + 1, x), expected, rtol=1e-9)


def test_preserves_shape():
    x = np.array([[0.5, 1.0], [2.0, 3.0]])
    result = inc_gamma_low(1.0, x)
    assert np.shape(result) == (2, 2)
    # s = 1: gamma(1, x) = 1 - e^-x
    np.testing.assert_allclose(result, 1.0 - np.exp(-x), rtol=RTOL)


def test_integer_array_input():
    x = np.array([1, 2])
    expected = np.array(
        [
            1.0 - 2.0 * math.exp(-1.0),  # 1 - 2*0.3678794 = 0.2642411
            1.0 - 3.0 * math.exp(-2.0),  # 1 - 3*0.1353353 = 0.5939942
        ]
    )
    np.testing.assert_allclose(inc_gamma_low(2.0, x), expected, rtol=RTOL)


def test_does_not_modify_input():
    x = np.array([0.0, 0.5, 2.0])
    original = x.copy()
    inc_gamma_low(1.5, x)
    np.testing.assert_array_equal(x, original)


# NOT SETTLED: the integral diverges for s <= 0 and no range for s is given; should negative non-integer s return the analytic continuation, inf/nan, or raise?
