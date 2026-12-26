import math

import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLStable


def make(hurst=0.5, alpha=1.5, len_low=0.0, len_scale=1.0, **kwargs):
    # rescale=1.0 is passed so that the lengths enter the formula unchanged
    return TPLStable(
        hurst=hurst,
        alpha=alpha,
        len_low=len_low,
        len_scale=len_scale,
        rescale=1.0,
        **kwargs,
    )


def half_e32(x):
    # 2H/alpha = 1/2 and s = 1 + 2H/alpha = 3/2 (used when H = alpha/4)
    # E_{3/2}(x) = 2 * (exp(-x) - sqrt(pi*x) * erfc(sqrt(x)))
    # so (1/2) * E_{3/2}(x) = exp(-x) - sqrt(pi*x) * erfc(sqrt(x))
    return math.exp(-x) - math.sqrt(math.pi * x) * math.erfc(math.sqrt(x))


def superposition(r, hurst, alpha, len_low, len_up):
    """Integrate the documented superposition of Stable modes numerically."""
    # rho(r) = int l^(2H) exp(-(r/l)^alpha) dl/l / int l^(2H) dl/l
    # with u = l^(2H) this is the mean of exp(-(r/u^(1/(2H)))^alpha)
    # over u in [len_low^(2H), len_up^(2H)]
    low, up = len_low ** (2 * hurst), len_up ** (2 * hurst)
    edges = low + (up - low) * np.linspace(0.0, 1.0, 401) ** 3
    nodes, weights = np.polynomial.legendre.leggauss(20)
    mid = 0.5 * (edges[1:] + edges[:-1])[:, None]
    half = 0.5 * np.diff(edges)[:, None]
    u = mid + half * nodes
    with np.errstate(over="ignore", divide="ignore"):
        lam = u ** (1.0 / (2 * hurst))
        values = np.exp(-((r / lam) ** alpha))
    return float(np.sum(values * weights * half) / (up - low))


@pytest.mark.parametrize(
    "r, expected",
    [
        # x = (1/2)^2 = 0.25
        # exp(-0.25) - sqrt(0.25*pi)*erfc(0.5)
        # = 0.778801 - 0.886227*0.479500 = 0.353855
        (1.0, half_e32(0.25)),
        # x = (2/2)^2 = 1
        # exp(-1) - sqrt(pi)*erfc(1) = 0.367879 - 1.772454*0.157299 = 0.089074
        (2.0, half_e32(1.0)),
    ],
)
def test_closed_form_gaussian_modes_without_lower_truncation(r, expected):
    model = make(hurst=0.5, alpha=2.0, len_low=0.0, len_scale=2.0)
    assert model.correlation(r) == pytest.approx(expected, abs=1e-7)


def test_closed_form_gaussian_modes_with_lower_truncation():
    model = make(hurst=0.5, alpha=2.0, len_low=1.0, len_scale=3.0)
    # len_up = 1 + 3 = 4, 2H = 1, r = 2
    # x_up = (2/4)^2 = 0.25, x_low = (2/1)^2 = 4
    # rho = (4*f(0.25) - 1*f(4)) / (4 - 1), with f = (2H/alpha)*E_{3/2}
    expected = (4.0 * half_e32(0.25) - half_e32(4.0)) / 3.0
    assert model.correlation(2.0) == pytest.approx(expected, abs=1e-7)


def test_closed_form_exponential_modes_with_lower_truncation():
    model = make(hurst=0.25, alpha=1.0, len_low=1.0, len_scale=3.0)
    # len_up = 4, 2H = 0.5, len_up^0.5 = 2, len_low^0.5 = 1, r = 1
    # x_up = 1/4, x_low = 1
    # rho = (2*f(0.25) - 1*f(1)) / (2 - 1)
    #     = 2*0.353855 - 0.089074 = 0.618636
    expected = 2.0 * half_e32(0.25) - half_e32(1.0)
    assert model.correlation(1.0) == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize(
    "hurst, alpha, len_low, len_scale",
    [
        (0.5, 1.5, 0.0, 1.0),
        (0.2, 1.5, 0.0, 10.0),
        (0.3, 0.8, 0.5, 2.0),
        (0.7, 1.8, 2.0, 5.0),
        (0.9, 2.0, 0.1, 1.0),
    ],
)
def test_matches_numerical_superposition(hurst, alpha, len_low, len_scale):
    model = make(hurst, alpha, len_low, len_scale)
    r = np.array([0.05, 0.3, 1.0, 2.5, 6.0])
    # upper truncation: len_up = len_low + len_scale
    expected = [
        superposition(ri, hurst, alpha, len_low, len_low + len_scale)
        for ri in r
    ]
    np.testing.assert_allclose(
        model.correlation(r), expected, rtol=0, atol=1e-6
    )


def test_default_optional_arguments():
    model = TPLStable(rescale=1.0)
    # documented defaults: H = 0.5, alpha = 1.5, len_low = 0, len_scale = 1
    expected = superposition(0.7, 0.5, 1.5, 0.0, 1.0)
    assert model.correlation(0.7) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("len_low", [0.0, 1.5])
def test_correlation_is_one_at_origin(len_low):
    model = make(hurst=0.4, alpha=1.2, len_low=len_low, len_scale=3.0)
    # E_s(0) = 1/(s-1) = alpha/(2H), so gamma(0) = 0 and rho(0) = 1
    assert model.correlation(0.0) == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize("len_low", [0.0, 1.0])
def test_bounded_and_decreasing(len_low):
    model = make(hurst=0.4, alpha=1.2, len_low=len_low, len_scale=3.0)
    rho = model.correlation(np.linspace(0.0, 10.0, 101))
    # positive weighted mean of decaying exponentials
    assert np.all(rho >= -1e-10)
    assert np.all(rho <= 1.0 + 1e-10)
    assert np.all(np.diff(rho) <= 1e-10)


def test_independent_of_variance_and_nugget():
    base = make(len_low=1.0, len_scale=2.0)
    other = make(len_low=1.0, len_scale=2.0, var=7.0, nugget=0.3)
    r = np.array([0.1, 1.0, 4.0])
    # the normalized correlation contains neither sigma^2 nor the nugget
    np.testing.assert_allclose(
        other.correlation(r), base.correlation(r), rtol=1e-12
    )


def test_scaling_all_lengths_leaves_correlation_unchanged():
    base = make(len_low=1.0, len_scale=2.0)
    scaled = make(len_low=10.0, len_scale=20.0)
    r = np.array([0.1, 1.0, 4.0])
    # the formula depends only on r/len_low, r/len_up and len_low/len_up
    np.testing.assert_allclose(
        scaled.correlation(10.0 * r), base.correlation(r), rtol=0, atol=1e-8
    )


# LOOKS WRONG: hurst has "Standard range: (0, 1)", I would expect (0, alpha/2), because the Notes require 0 < H < alpha/2, which is narrower for alpha < 2.

# NOT SETTLED: the documentation shown does not say how `rescale` enters the TPL formula; does it divide len_low and len_up, or act on r in another way?
