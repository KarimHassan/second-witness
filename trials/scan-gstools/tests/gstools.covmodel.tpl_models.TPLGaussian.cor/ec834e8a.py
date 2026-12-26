import math

import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLGaussian

# With len_low = 0 the documented variogram gives the normalized correlation
#   cor(h) = H * E_{1+H}(h^2),  h = r / len_up,  len_up = len_scale
# where E_s(x) = int_1^inf exp(-x t) t^(-s) dt.
# Substituting u = t^(-H) gives
#   cor(h) = int_0^1 exp(-h^2 * u^(-1/H)) du

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(600)
_U = 0.5 * (_NODES + 1.0)
_W = 0.5 * _WEIGHTS


def expected_cor(h, hurst):
    h = np.atleast_1d(np.asarray(h, dtype=float))
    with np.errstate(over="ignore", under="ignore"):
        integrand = np.exp(-np.outer(h**2, _U ** (-1.0 / hurst)))
    return integrand @ _W


def closed_form_half(h):
    # E_{1/2}(x) = sqrt(pi / x) * erfc(sqrt(x))
    # E_{3/2}(x) = (exp(-x) - x * E_{1/2}(x)) / (1/2)
    # 0.5 * E_{3/2}(h^2) = exp(-h^2) - sqrt(pi) * h * erfc(h)
    return math.exp(-(h**2)) - math.sqrt(math.pi) * h * math.erfc(h)


@pytest.mark.parametrize(
    "h, value",
    [
        # exp(-0.25) - 1.7724539 * 0.5 * 0.4795001
        # = 0.7788008 - 0.4249459 = 0.3538549
        (0.5, 0.3538549),
        # exp(-1) - 1.7724539 * 1 * 0.1572992
        # = 0.3678794 - 0.2788056 = 0.0890739
        (1.0, 0.0890739),
        # exp(-4) - 1.7724539 * 2 * 0.0046777
        # = 0.0183156 - 0.0165821 = 0.0017335
        (2.0, 0.0017335),
    ],
)
def test_cor_hurst_half_numeric_values(h, value):
    model = TPLGaussian(hurst=0.5)
    assert model.cor(h) == pytest.approx(value, abs=5e-7)


@pytest.mark.parametrize("h", [0.01, 0.1, 0.3, 0.7, 1.0, 1.5, 2.5, 3.0])
def test_cor_hurst_half_closed_form(h):
    model = TPLGaussian(hurst=0.5)
    # exp(-h^2) - sqrt(pi) * h * erfc(h)
    assert model.cor(h) == pytest.approx(
        closed_form_half(h), rel=1e-8, abs=1e-12
    )


@pytest.mark.parametrize("hurst", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_cor_matches_exponential_integral(hurst):
    model = TPLGaussian(hurst=hurst)
    h = np.array([0.1, 0.5, 1.0, 2.0, 3.0])
    # H * E_{1+H}(h^2) = int_0^1 exp(-h^2 * u^(-1/H)) du
    np.testing.assert_allclose(
        model.cor(h), expected_cor(h, hurst), rtol=1e-7, atol=1e-12
    )


@pytest.mark.parametrize("hurst", [0.1, 0.5, 0.9])
def test_cor_is_one_at_origin(hurst):
    model = TPLGaussian(hurst=hurst)
    # H * E_{1+H}(0) = H * (1 / H) = 1
    assert model.cor(0.0) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("hurst", [0.2, 0.5, 0.8])
def test_cor_decreases_within_unit_interval(hurst):
    model = TPLGaussian(hurst=hurst)
    values = np.asarray(model.cor(np.linspace(0.0, 4.0, 81)))
    assert np.all(values >= 0.0)
    assert np.all(values <= 1.0 + 1e-12)
    assert np.all(np.diff(values) < 0.0)


def test_cor_vanishes_at_large_distance():
    model = TPLGaussian(hurst=0.5)
    # H * E_{1+H}(100) < H * exp(-100) / 100, about 2e-46
    assert model.cor(10.0) == pytest.approx(0.0, abs=1e-12)


def test_cor_preserves_array_shape():
    model = TPLGaussian(hurst=0.5)
    h = np.array([[0.5, 1.0], [1.5, 2.0]])
    result = np.asarray(model.cor(h))
    assert result.shape == (2, 2)
    # exp(-h^2) - sqrt(pi) * h * erfc(h), element by element
    expected = np.vectorize(closed_form_half)(h)
    np.testing.assert_allclose(result, expected, rtol=1e-8)


@pytest.mark.parametrize("len_scale", [0.5, 1.0, 7.0])
def test_cor_takes_normalized_distance(len_scale):
    model = TPLGaussian(hurst=0.5, len_scale=len_scale, var=3.0)
    # h is already normalized, so len_scale and var do not enter:
    # cor(1) = exp(-1) - sqrt(pi) * erfc(1) = 0.0890739
    assert model.cor(1.0) == pytest.approx(closed_form_half(1.0), rel=1e-8)


@pytest.mark.parametrize("hurst", [0.25, 0.5, 0.75])
def test_correlation_equals_cor_of_scaled_distance(hurst):
    model = TPLGaussian(hurst=hurst, len_scale=4.0)
    r = np.array([0.4, 2.0, 4.0, 8.0])
    # len_low = 0, so len_up = 0 + 4 = 4 and h = r / 4
    h = r / 4.0
    np.testing.assert_allclose(model.cor(h), model.correlation(r), rtol=1e-8)
    np.testing.assert_allclose(
        model.correlation(r), expected_cor(h, hurst), rtol=1e-7
    )


# LOOKS WRONG: "the length scale of this model is equivalent by the integration range, l = l_up - l_low", but I would expect these to differ, since integrating the stated correlation for l_low = 0 gives l_up * sqrt(pi)/2 * H/(H + 1/2).
# NOT SETTLED: cor(h) has no len_low argument or stated normalization length; when len_low > 0, is h equal to r/len_up or r/len_scale, and should cor include the lower truncation or remain H*E_{1+H}(h^2)?
