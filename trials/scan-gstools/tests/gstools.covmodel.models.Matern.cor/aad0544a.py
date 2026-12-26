import numpy as np
import pytest

from gstools.covmodel.models import Matern


def evaluate(nu, h):
    # len_scale = 1 and the standard rescale s = 1, so h equals r and s*r/l
    model = Matern(dim=1, len_scale=1.0, nu=nu)
    return np.asarray(model.cor(np.asarray(h, dtype=float)), dtype=float)


DISTANCES = np.array([0.1, 0.5, 1.0, 2.0, 5.0])


def test_nu_one_half_is_exponential():
    # nu = 1/2: rho = exp(-x), x = sqrt(0.5) * h
    x = np.sqrt(0.5) * DISTANCES
    np.testing.assert_allclose(evaluate(0.5, DISTANCES), np.exp(-x), rtol=1e-8)


def test_nu_three_halves_closed_form():
    # nu = 3/2: rho = (1 + x) * exp(-x), x = sqrt(1.5) * h
    x = np.sqrt(1.5) * DISTANCES
    expected = (1 + x) * np.exp(-x)
    np.testing.assert_allclose(evaluate(1.5, DISTANCES), expected, rtol=1e-8)


def test_nu_five_halves_closed_form():
    # nu = 5/2: rho = (1 + x + x^2/3) * exp(-x), x = sqrt(2.5) * h
    x = np.sqrt(2.5) * DISTANCES
    expected = (1 + x + x**2 / 3) * np.exp(-x)
    np.testing.assert_allclose(evaluate(2.5, DISTANCES), expected, rtol=1e-8)


def test_nu_seven_halves_closed_form():
    # nu = 7/2: rho = (1 + x + 2x^2/5 + x^3/15) * exp(-x), x = sqrt(3.5) * h
    x = np.sqrt(3.5) * DISTANCES
    expected = (1 + x + 2 * x**2 / 5 + x**3 / 15) * np.exp(-x)
    np.testing.assert_allclose(evaluate(3.5, DISTANCES), expected, rtol=1e-8)


def test_nu_one_uses_bessel_k1():
    # nu = 1: 2^0 / Gamma(1) = 1, x = h, rho = x * K_1(x)
    # h = 1: 1 * K_1(1) = 0.6019072301972346
    # h = 2: 2 * K_1(2) = 2 * 0.13986588181652243 = 0.27973176363304486
    expected = [0.6019072301972346, 0.27973176363304486]
    np.testing.assert_allclose(evaluate(1.0, [1.0, 2.0]), expected, rtol=1e-8)


def test_nu_four_uses_bessel_k4():
    # nu = 4, h = 1: x = sqrt(4) * 1 = 2
    # rho = 2^-3 / Gamma(4) * 2^4 * K_4(2) = K_4(2) / 3
    # K_4(2) = 2.1959159274119584 (recurrence from K_0(2), K_1(2))
    # rho = 0.7319719758039861
    np.testing.assert_allclose(
        evaluate(4.0, [1.0]), [2.1959159274119584 / 3], rtol=1e-8
    )


def test_nu_below_switch_is_not_yet_gaussian():
    # nu = n + 1/2 with n = 19:
    # rho = exp(-x) * n!/(2n)! * sum_k (n+k)!/(k!(n-k)!) * (2x)^(n-k)
    from math import factorial

    n, nu = 19, 19.5
    h = np.array([0.5, 1.0, 2.0])
    x = np.sqrt(nu) * h
    total = sum(
        factorial(n + k)
        / (factorial(k) * factorial(n - k))
        * (2 * x) ** (n - k)
        for k in range(n + 1)
    )
    expected = np.exp(-x) * factorial(n) / factorial(2 * n) * total
    np.testing.assert_allclose(evaluate(nu, h), expected, rtol=1e-7)


@pytest.mark.parametrize("nu", [21.0, 25.0, 30.0, 50.0])
def test_large_nu_is_gaussian(nu):
    # rho = exp(-(h/2)^2)
    # h = 0.5: exp(-0.0625); h = 1: exp(-0.25)
    # h = 2: exp(-1); h = 4: exp(-4)
    expected = np.exp([-0.0625, -0.25, -1.0, -4.0])
    np.testing.assert_allclose(
        evaluate(nu, [0.5, 1.0, 2.0, 4.0]), expected, rtol=1e-10
    )


@pytest.mark.parametrize("nu", [0.2, 0.5, 1.0, 2.7, 10.0, 25.0])
def test_correlation_at_zero_is_one(nu):
    # limit of the correlation function for r -> 0 is 1
    np.testing.assert_allclose(evaluate(nu, [0.0]), [1.0], rtol=1e-8)


@pytest.mark.parametrize("nu", [1.0, 2.5, 10.0])
def test_correlation_near_zero_is_close_to_one(nu):
    # for nu >= 1 the deviation from 1 at h = 1e-8 is far below 1e-10
    np.testing.assert_allclose(evaluate(nu, [1e-8]), [1.0], atol=1e-10)


@pytest.mark.parametrize("nu", [0.2, 0.7, 1.0, 3.3, 12.0, 25.0])
def test_correlation_is_bounded_and_decreasing(nu):
    h = np.linspace(0.01, 8.0, 200)
    result = evaluate(nu, h)
    assert result.shape == h.shape
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0)
    assert np.all(result <= 1)
    assert np.all(np.diff(result) < 0)


@pytest.mark.parametrize("nu", [0.5, 1.0, 10.0])
def test_correlation_vanishes_at_large_distance(nu):
    result = evaluate(nu, [1e3])
    np.testing.assert_allclose(result, [0.0], atol=1e-12)


def test_two_dimensional_input_keeps_shape():
    # nu = 1/2: rho = exp(-sqrt(0.5) * h)
    h = np.array([[0.5, 1.0], [2.0, 3.0]])
    result = evaluate(0.5, h)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.exp(-np.sqrt(0.5) * h), rtol=1e-8)


# LOOKS WRONG: the formula uses sqrt(nu)*r/l and cites Rasmussen, I would expect sqrt(2*nu)*r/l from that source, so nu=0.5 here gives exp(-sqrt(0.5)*r/l) instead of exp(-r/l) (the stated Gaussian limit does agree with sqrt(nu)).

# NOT SETTLED: the argument of cor(h) is not defined; is h the raw ratio r/len_scale, or does it already include the rescale factor s?
