import math

import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLGaussian

ATOL = 1e-8


def _f_half(a):
    # For H = 0.5:
    # E_{1.5}(x) = 2 * (exp(-x) - sqrt(pi * x) * erfc(sqrt(x)))
    # so H * E_{1.5}(a^2) = exp(-a^2) - sqrt(pi) * a * erfc(a)
    return math.exp(-(a**2)) - math.sqrt(math.pi) * a * math.erfc(a)


def _superposition(r, hurst, len_low, len_up):
    """Normalized superposition of Gaussian modes by Gauss-Legendre quadrature.

    rho(r) = int lam^(2H-1) exp(-(r/lam)^2) dlam / int lam^(2H-1) dlam
    With u = lam^(2H), this is the mean of exp(-(r / u^(1/(2H)))^2)
    over u in [len_low^(2H), len_up^(2H)].
    """
    nodes, weights = np.polynomial.legendre.leggauss(400)
    u_low = len_low ** (2 * hurst)
    u_up = len_up ** (2 * hurst)
    u = 0.5 * (u_up - u_low) * nodes + 0.5 * (u_up + u_low)
    lam = u ** (1.0 / (2 * hurst))
    return float(0.5 * np.sum(weights * np.exp(-((r / lam) ** 2))))


@pytest.mark.parametrize("len_low", [0.0, 0.5, 3.0])
@pytest.mark.parametrize("hurst", [0.2, 0.5, 0.8])
def test_correlation_is_one_at_origin(hurst, len_low):
    model = TPLGaussian(len_scale=2.0, hurst=hurst, len_low=len_low)
    # E_{1+H}(0) = 1/H, so H * (lu^2H - ll^2H) / H / (lu^2H - ll^2H) = 1
    assert float(model.correlation(0.0)) == pytest.approx(1.0, abs=ATOL)


@pytest.mark.parametrize("r", [0.1, 1.0, 2.0, 5.0])
def test_correlation_without_lower_truncation_half_hurst(r):
    model = TPLGaussian(len_scale=2.0, hurst=0.5, len_low=0.0)
    # len_up = 0 + 2 = 2; rho = H * E_{1.5}((r/2)^2) = f(r/2)
    expected = _f_half(r / 2.0)
    assert float(model.correlation(r)) == pytest.approx(expected, abs=ATOL)


@pytest.mark.parametrize("r", [0.1, 1.0, 1.5, 4.0])
def test_correlation_with_lower_truncation_half_hurst(r):
    model = TPLGaussian(len_scale=2.0, hurst=0.5, len_low=1.0)
    # len_up = 1 + 2 = 3, 2H = 1
    # rho = (3 * f(r/3) - 1 * f(r/1)) / (3 - 1)
    expected = (3.0 * _f_half(r / 3.0) - 1.0 * _f_half(r)) / 2.0
    assert float(model.correlation(r)) == pytest.approx(expected, abs=ATOL)


@pytest.mark.parametrize("r", [0.2, 1.0, 3.0])
@pytest.mark.parametrize("hurst", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_correlation_matches_superposition_of_modes(hurst, r):
    model = TPLGaussian(len_scale=2.5, hurst=hurst, len_low=0.5)
    # len_low = 0.5, len_up = 0.5 + 2.5 = 3.0
    # expected = integral of the Gaussian modes over [0.5, 3.0], normalized
    expected = _superposition(r, hurst, 0.5, 3.0)
    assert float(model.correlation(r)) == pytest.approx(expected, abs=ATOL)


@pytest.mark.parametrize("r", [0.5, 2.0, 6.0])
@pytest.mark.parametrize("hurst", [0.3, 0.5, 0.7])
def test_correlation_matches_superposition_from_zero(hurst, r):
    model = TPLGaussian(len_scale=4.0, hurst=hurst)
    # len_low = 0 (default), len_up = 4
    # expected = mean of exp(-(r / u^(1/(2H)))^2) for u in [0, 4^(2H)]
    expected = _superposition(r, hurst, 0.0, 4.0)
    assert float(model.correlation(r)) == pytest.approx(expected, abs=1e-7)


def test_correlation_default_hurst_and_len_low():
    model = TPLGaussian()
    # defaults: H = 0.5, len_low = 0, len_scale = 1, so len_up = 1
    # rho(1) = exp(-1) - sqrt(pi) * erfc(1)
    #        = 0.367879441 - 1.772453851 * 0.157299207 = 0.089073...
    expected = math.exp(-1.0) - math.sqrt(math.pi) * math.erfc(1.0)
    assert float(model.correlation(1.0)) == pytest.approx(expected, abs=ATOL)


def test_correlation_array_input_keeps_shape_and_values():
    model = TPLGaussian(len_scale=2.0, hurst=0.5, len_low=1.0)
    r = np.array([[0.0, 0.5], [1.0, 3.0]])
    # rho = (3 * f(r/3) - f(r)) / 2, element by element
    expected = np.array(
        [[(3 * _f_half(x / 3) - _f_half(x)) / 2 for x in row] for row in r]
    )
    result = np.asarray(model.correlation(r))
    assert result.shape == r.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=ATOL)


def test_correlation_independent_of_variance_nugget_and_dim():
    model = TPLGaussian(
        dim=2, var=7.0, nugget=0.3, len_scale=2.0, hurst=0.5, len_low=1.0
    )
    # normalized correlation: (3 * f(1/3) - f(1)) / 2, no var or nugget
    expected = (3 * _f_half(1.0 / 3.0) - _f_half(1.0)) / 2
    assert float(model.correlation(1.0)) == pytest.approx(expected, abs=ATOL)


def test_correlation_follows_changed_parameters():
    model = TPLGaussian(len_scale=1.0, hurst=0.3)
    model.len_scale = 2.0
    model.len_low = 1.0
    model.hurst = 0.5
    # now len_up = 1 + 2 = 3, rho(2) = (3 * f(2/3) - f(2)) / 2
    expected = (3 * _f_half(2.0 / 3.0) - _f_half(2.0)) / 2
    assert model.len_up == pytest.approx(3.0)
    assert float(model.correlation(2.0)) == pytest.approx(expected, abs=ATOL)


def test_correlation_decreases_and_stays_in_unit_interval():
    model = TPLGaussian(len_scale=3.0, hurst=0.6, len_low=0.2)
    r = np.linspace(0.0, 8.0, 81)
    # a positive average of decreasing Gaussians is decreasing, within [0, 1]
    rho = np.asarray(model.correlation(r))
    assert np.all(np.diff(rho) < 0)
    assert np.all(rho >= -ATOL)
    assert np.all(rho <= 1.0 + ATOL)


def test_correlation_vanishes_at_large_distance():
    model = TPLGaussian(len_scale=1.0, hurst=0.5, len_low=0.5)
    # largest mode is lambda = 1.5; exp(-(100/1.5)^2) is numerically zero
    assert float(model.correlation(100.0)) == pytest.approx(0.0, abs=ATOL)

# LOOKS WRONG: "len_scale" (len_up - len_low) is called equivalent to the integration range, but I would expect it to be only the truncation width, because integrating the stated correlation with len_low=0 gives len_scale*sqrt(pi)*H/(2H+1), about 0.443*len_scale for H=0.5.
# NOT SETTLED: The effect of `rescale` on r, len_low and len_up is not defined in the documentation shown; does it divide both truncation scales before they enter the correlation formula?
