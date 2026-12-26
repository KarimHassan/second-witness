import math

import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLExponential

# With len_low = 0, len_up = len_scale and the documented variogram gives
#   correlation(r) = 2H * E_{1+2H}(r / len_up)
# so the normalized correlation is cor(h) = 2H * E_{1+2H}(h), with h = r / len_up.


def _model(hurst, **kwargs):
    return TPLExponential(hurst=hurst, len_low=0.0, **kwargs)


def _superposition(h, hurst):
    # Normalized superposition of exponential modes on (0, 1):
    #   int_0^1 exp(-h/l) * 2H * l^(2H-1) dl
    # Substituting w = l^(2H) gives int_0^1 exp(-h * w^(-1/(2H))) dw
    nodes, weights = np.polynomial.legendre.leggauss(400)
    w = 0.5 * (nodes + 1.0)
    return float(np.sum(0.5 * weights * np.exp(-h * w ** (-1.0 / (2 * hurst)))))


@pytest.mark.parametrize("hurst", [0.1, 0.25, 0.4, 0.5])
def test_cor_is_one_at_origin(hurst):
    # 2H * E_{1+2H}(0) = 2H * 1/(2H) = 1
    result = _model(hurst).cor(np.array([0.0]))
    np.testing.assert_allclose(result, [1.0], rtol=1e-8)


@pytest.mark.parametrize(
    "h, expected",
    [
        # E_2(x) = exp(-x) - x * E_1(x), and 2H = 1
        # 0.6065306597 - 0.5 * 0.5597735948 = 0.3266438623
        (0.5, 0.3266438623),
        # 0.3678794412 - 1.0 * 0.2193839344 = 0.1484955068
        (1.0, 0.1484955068),
        # 0.1353352832 - 2.0 * 0.0489005107 = 0.0375342618
        (2.0, 0.0375342618),
    ],
)
def test_cor_hurst_half_matches_e2(h, expected):
    result = _model(0.5).cor(np.array([h]))
    np.testing.assert_allclose(result, [expected], rtol=1e-7)


@pytest.mark.parametrize("h", [0.01, 0.25, 1.0, 2.0, 5.0])
def test_cor_hurst_quarter_closed_form(h):
    # E_{1/2}(x) = sqrt(pi/x) * erfc(sqrt(x))
    # E_{3/2}(x) = (exp(-x) - x * E_{1/2}(x)) / (1/2)
    # cor = 2H * E_{3/2}(h) = exp(-h) - sqrt(pi*h) * erfc(sqrt(h))
    # e.g. h = 1: 0.3678794 - 1.7724539 * 0.1572992 = 0.0890739
    expected = math.exp(-h) - math.sqrt(math.pi * h) * math.erfc(math.sqrt(h))
    result = _model(0.25).cor(np.array([h]))
    np.testing.assert_allclose(result, [expected], rtol=1e-7)


@pytest.mark.parametrize("hurst", [0.1, 0.3, 0.45])
@pytest.mark.parametrize("h", [0.1, 0.7, 1.5, 3.0])
def test_cor_matches_superposition_of_exponential_modes(hurst, h):
    # expected = 2H * E_{1+2H}(h), evaluated by quadrature of the mode integral
    expected = _superposition(h, hurst)
    result = _model(hurst).cor(np.array([h]))
    np.testing.assert_allclose(result, [expected], rtol=1e-6, atol=1e-9)


def test_cor_array_shape_and_values():
    h = np.array([[0.0, 0.5], [1.0, 2.0]])
    # E_2 values as derived for H = 0.5 above
    expected = np.array([[1.0, 0.3266438623], [0.1484955068, 0.0375342618]])
    result = _model(0.5).cor(h)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-7)


@pytest.mark.parametrize("hurst", [0.1, 0.25, 0.45])
def test_cor_decreases_and_stays_in_unit_interval(hurst):
    result = np.asarray(_model(hurst).cor(np.linspace(0.0, 10.0, 101)))
    assert np.all(result > 0.0)
    assert np.all(result <= 1.0 + 1e-10)
    assert np.all(np.diff(result) < 0.0)


def test_cor_vanishes_at_large_distance():
    # E_s(x) <= exp(-x) / x, so 2H * E_{1+2H}(50) < exp(-50) / 50 ~ 4e-24
    result = _model(0.25).cor(np.array([50.0]))
    np.testing.assert_allclose(result, [0.0], atol=1e-12)


def test_cor_independent_of_scale_and_variance():
    h = np.array([0.5, 1.0, 2.0])
    base = _model(0.3).cor(h)
    other = _model(0.3, len_scale=7.0, var=4.0, nugget=1.5).cor(h)
    np.testing.assert_allclose(other, base, rtol=1e-10)


def test_correlation_uses_cor_of_distance_over_len_up():
    model = _model(0.5, len_scale=4.0, rescale=1.0)
    # len_up = 0 + 4; h = r / 4 = 0.5, 1, 2
    r = np.array([2.0, 4.0, 8.0])
    expected = [0.3266438623, 0.1484955068, 0.0375342618]
    np.testing.assert_allclose(model.cor(r / 4.0), expected, rtol=1e-7)
    np.testing.assert_allclose(model.correlation(r), expected, rtol=1e-7)


# LOOKS WRONG: the Notes give the Hurst range as 0<H<1/2, but the parameter list gives the standard range (0, 1) with default 0.5; I would expect one consistent range that states whether the default 0.5 is allowed, since the default lies outside 0<H<1/2.
# NOT SETTLED: the documentation of cor(h) does not say which length h is normalized by or how len_low > 0 enters; should cor(h) then be the len_low = 0 form 2H*E_{1+2H}(h), or the two-scale truncated form (and with h = r/len_up, r/len_scale or another ratio)?
