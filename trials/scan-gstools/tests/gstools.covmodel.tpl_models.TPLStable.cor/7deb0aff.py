import math

import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLStable

# With len_low = 0 we have len_up = len_scale. The documented variogram then gives
#   cor(h) = p * E_{1+p}(h**alpha),  p = 2H/alpha,  h = r / len_up


def make(alpha, hurst, **kwargs):
    return TPLStable(alpha=alpha, hurst=hurst, len_low=0.0, **kwargs)


def closed_form_half(x):
    # For p = 1/2:
    #   E_{1/2}(x) = sqrt(pi/x) * erfc(sqrt(x))
    #   E_{3/2}(x) = (exp(-x) - x * E_{1/2}(x)) / (1/2)
    #   cor = 1/2 * E_{3/2}(x) = exp(-x) - sqrt(pi*x) * erfc(sqrt(x))
    return math.exp(-x) - math.sqrt(math.pi * x) * math.erfc(math.sqrt(x))


def superposition(h, alpha, hurst, n=400_000):
    # Normalized superposition of the stable modes on (0, 1):
    #   int_0^1 exp(-(h/l)**alpha) * 2H * l**(2H-1) dl
    # Substituting u = l**(2H):
    #   int_0^1 exp(-h**alpha * u**(-alpha/(2H))) du   (midpoint rule)
    u = (np.arange(n) + 0.5) / n
    return np.mean(np.exp(-(h**alpha) * u ** (-alpha / (2 * hurst))))


@pytest.mark.parametrize("alpha, hurst", [(2.0, 0.5), (1.0, 0.25), (1.5, 0.375)])
@pytest.mark.parametrize("h", [0.1, 0.5, 1.0, 2.0])
def test_cor_matches_closed_form(alpha, hurst, h):
    model = make(alpha, hurst)
    # p = 2*hurst/alpha = 1/2 for every pair; x = h**alpha
    expected = closed_form_half(h**alpha)
    np.testing.assert_allclose(model.cor(h), expected, rtol=1e-6, atol=1e-10)


def test_cor_hand_value_gaussian_modes():
    model = make(2.0, 0.5)
    # x = 1: exp(-1) - sqrt(pi) * erfc(1)
    #      = 0.3678794412 - 1.7724538509 * 0.1572992071
    #      = 0.3678794412 - 0.2788055853 = 0.0890738559
    np.testing.assert_allclose(model.cor(1.0), 0.0890738559, rtol=1e-6)


def test_cor_hand_value_exponential_modes():
    model = make(1.0, 0.25)
    # x = 0.25: exp(-0.25) - sqrt(0.25*pi) * erfc(0.5)
    #         = 0.7788007831 - 0.8862269255 * 0.4795001222
    #         = 0.7788007831 - 0.4249459 = 0.3538549
    np.testing.assert_allclose(model.cor(0.25), 0.3538549, rtol=1e-6)


@pytest.mark.parametrize(
    "alpha, hurst",
    [(1.5, 0.5), (2.0, 0.8), (2.0, 0.1), (1.0, 0.3), (0.8, 0.2)],
)
@pytest.mark.parametrize("h", [0.01, 0.3, 1.0, 2.5])
def test_cor_matches_superposition_of_modes(alpha, hurst, h):
    model = make(alpha, hurst)
    # expected = int_0^1 exp(-h**alpha * u**(-alpha/(2*hurst))) du
    expected = superposition(h, alpha, hurst)
    np.testing.assert_allclose(model.cor(h), expected, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("alpha, hurst", [(1.5, 0.5), (2.0, 0.5), (1.0, 0.25)])
def test_cor_is_one_at_origin(alpha, hurst):
    model = make(alpha, hurst)
    # p * E_{1+p}(0) = p * (1/p) = 1
    np.testing.assert_allclose(model.cor(0.0), 1.0, rtol=1e-8)


def test_cor_vanishes_far_away():
    model = make(2.0, 0.5)
    # x = 10**2 = 100: cor <= exp(-100) = 3.7e-44, so effectively 0
    np.testing.assert_allclose(model.cor(10.0), 0.0, atol=1e-12)


def test_cor_array_input():
    model = make(2.0, 0.5)
    h = np.array([[0.0, 0.5], [1.0, 2.0]])
    # entries: 1 at h = 0, otherwise closed form with x = h**2
    expected = np.array(
        [
            [1.0, closed_form_half(0.25)],
            [closed_form_half(1.0), closed_form_half(4.0)],
        ]
    )
    result = model.cor(h)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-10)


def test_cor_is_decreasing_and_bounded():
    model = make(1.5, 0.5)
    result = np.asarray(model.cor(np.linspace(0.0, 3.0, 50)))
    # a positive mixture of decreasing stable correlations stays in [0, 1]
    assert np.all(np.diff(result) < 0)
    assert np.all(result >= 0)
    assert np.all(result <= 1 + 1e-10)


@pytest.mark.parametrize("len_scale", [0.5, 1.0, 7.0])
def test_cor_is_independent_of_scale_var_and_nugget(len_scale):
    model = make(2.0, 0.5, len_scale=len_scale, var=3.0, nugget=0.7)
    # normalized argument h = 1: same value 0.0890738559 for every model
    np.testing.assert_allclose(model.cor(1.0), 0.0890738559, rtol=1e-6)


def test_cor_agrees_with_correlation_without_lower_truncation():
    model = make(2.0, 0.5, len_scale=4.0)
    r = np.array([2.0, 4.0, 8.0])
    # len_up = 0 + 4 = 4, so h = r/4 = [0.5, 1, 2] and x = h**2 = [0.25, 1, 4]
    expected = [closed_form_half(x) for x in (0.25, 1.0, 4.0)]
    np.testing.assert_allclose(model.cor(r / 4.0), expected, rtol=1e-6)
    np.testing.assert_allclose(model.correlation(r), expected, rtol=1e-6)


# LOOKS WRONG: the Notes require 0<H<alpha/2 but the standard range of hurst is (0, 1), I would expect an upper limit of alpha/2, because for alpha<2 the stated range admits values the Notes exclude (e.g. alpha=1, H=0.8).

# NOT SETTLED: cor(h) takes only a normalized distance and no formula is given for it when len_low > 0; is h then r/len_up or r/len_scale, and should cor include the lower truncation or always be the len_low = 0 form?
