import math

import numpy as np
import pytest

from gstools.tools.special import tpl_gau_spec_dens

# Derivation used for all expected values.
# The TPLGaussian correlation (GSTools model definition) is a power-law
# superposition of Gaussian modes. For len_low = 0 and l = len_scale:
#   rho(r) = int_0^l 2H lam^(2H-1) / l^(2H) * exp(-(r/lam)^2) dlam
#          = H * E_{1+H}((r/l)^2)
# The d-dimensional Fourier transform, normalized to integrate to 1 over R^d,
# of exp(-(r/lam)^2) is (lam / (2 sqrt(pi)))^d * exp(-(k lam)^2 / 4).
# With s = lam / l:
#   S(k) = (l/(2 sqrt(pi)))^d * 2H * int_0^1 s^(2H+d-1) exp(-(k l s)^2/4) ds
# For len_low > 0 the GSTools TPL models use l_low = len_low,
# l_up = len_low + len_scale, and
#   S = (l_up^(2H) S0(l_up) - l_low^(2H) S0(l_low)) / (l_up^(2H) - l_low^(2H))

SQRT_PI = math.sqrt(math.pi)


def _quad(func, a, b, n=400):
    x, w = np.polynomial.legendre.leggauss(n)
    nodes = 0.5 * (b - a) * x + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(w * func(nodes))


def _reference(k, dim, length, hurst):
    # substitution s = t^4 smooths the endpoint behaviour at s = 0
    def integrand(t):
        return (
            4.0
            * t ** (4.0 * (2.0 * hurst + dim) - 1.0)
            * np.exp(-((k * length * t**4) ** 2) / 4.0)
        )

    pref = (length / (2.0 * SQRT_PI)) ** dim * 2.0 * hurst
    return pref * _quad(integrand, 0.0, 1.0)


def _value(*args, **kwargs):
    return float(np.squeeze(tpl_gau_spec_dens(*args, **kwargs)))


def test_closed_form_1d():
    # d=1, H=0.5, l=2, k=1: a = (k l)^2/4 = 1
    # int_0^1 s exp(-s^2) ds = (1 - e^-1)/2; prefactor (1/sqrt(pi)) * 1
    # S = (1 - e^-1) / (2 sqrt(pi))
    expected = (1.0 - math.exp(-1.0)) / (2.0 * SQRT_PI)
    assert _value(1.0, 1, 2.0, 0.5) == pytest.approx(expected, rel=1e-7)


def test_closed_form_2d():
    # d=2, H=0.5, l=2, k=1: int_0^1 s^2 exp(-s^2) ds
    #   = sqrt(pi)/4 * erf(1) - e^-1/2; prefactor (1/sqrt(pi))^2 * 1 = 1/pi
    expected = (SQRT_PI / 4.0 * math.erf(1.0) - math.exp(-1.0) / 2.0) / math.pi
    assert _value(1.0, 2, 2.0, 0.5) == pytest.approx(expected, rel=1e-7)


def test_closed_form_3d():
    # d=3, H=0.5, l=2, k=1: int_0^1 s^3 exp(-s^2) ds = (1 - 2 e^-1)/2
    # prefactor pi^(-3/2)
    expected = (1.0 - 2.0 * math.exp(-1.0)) / 2.0 / math.pi**1.5
    assert _value(1.0, 3, 2.0, 0.5) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("hurst", [0.25, 0.5, 0.8])
def test_value_at_origin(dim, hurst):
    # k=0: int_0^1 s^(2H+d-1) ds = 1/(2H+d)
    # S(0) = (l/(2 sqrt(pi)))^d * 2H/(2H+d), with l = 1.5
    expected = (1.5 / (2.0 * SQRT_PI)) ** dim * 2.0 * hurst / (2.0 * hurst + dim)
    assert _value(0.0, dim, 1.5, hurst) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("hurst", [0.25, 0.5, 0.8])
@pytest.mark.parametrize("k", [0.1, 1.0, 4.0])
def test_matches_mode_superposition(dim, hurst, k):
    # expected = S(k) integral from the header, evaluated by Gauss quadrature
    expected = _reference(k, dim, 1.7, hurst)
    assert _value(k, dim, 1.7, hurst) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("hurst", [0.25, 0.5, 0.8])
def test_large_k_power_law(dim, hurst):
    # for k l >> 1 the upper limit of the s-integral can be taken to infinity:
    # S = (l/(2 sqrt(pi)))^d * H * Gamma(H + d/2) * (2/(k l))^(2H+d)
    # here l = 1, k = 50
    expected = (
        (1.0 / (2.0 * SQRT_PI)) ** dim
        * hurst
        * math.gamma(hurst + dim / 2.0)
        * (2.0 / 50.0) ** (2.0 * hurst + dim)
    )
    assert _value(50.0, dim, 1.0, hurst) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_integrates_to_one(dim):
    # rho(0) = 1, so the integral of S over R^d is 1
    hurst, length, k_max = 0.5, 2.0, 20.0
    surface = {1: lambda k: 2.0 + 0.0 * k,
               2: lambda k: 2.0 * math.pi * k,
               3: lambda k: 4.0 * math.pi * k**2}[dim]

    def radial(k):
        return surface(k) * np.array([_value(ki, dim, length, hurst) for ki in k])

    inner = _quad(radial, 0.0, k_max, n=200)
    # tail: S ~ C k^-(2H+d), so int_K^inf = surface(1) * C * K^(-2H)/(2H)
    coeff = (
        (length / (2.0 * SQRT_PI)) ** dim
        * hurst
        * math.gamma(hurst + dim / 2.0)
        * (2.0 / length) ** (2.0 * hurst + dim)
    )
    tail = surface(1.0) * coeff * k_max ** (-2.0 * hurst) / (2.0 * hurst)
    assert inner + tail == pytest.approx(1.0, rel=1e-5)


def test_lower_truncation_closed_form():
    # d=1, H=0.5, len_low=1, len_scale=2 -> l_up = 3, k=1
    # l^(2H) S0(l) = (1 - exp(-l^2/4)) / sqrt(pi)
    # S = [(1 - e^-2.25) - (1 - e^-0.25)] / sqrt(pi) / (3 - 1)
    expected = (math.exp(-0.25) - math.exp(-2.25)) / (2.0 * SQRT_PI)
    result = _value(1.0, 1, 2.0, 0.5, len_low=1.0)
    assert result == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("hurst", [0.25, 0.8])
def test_lower_truncation_superposition(dim, hurst):
    # len_low=0.5, len_scale=2 -> l_up = 2.5
    # S = (2.5^(2H) S0(2.5) - 0.5^(2H) S0(0.5)) / (2.5^(2H) - 0.5^(2H))
    up, low = 2.5 ** (2.0 * hurst), 0.5 ** (2.0 * hurst)
    expected = (
        up * _reference(1.3, dim, 2.5, hurst)
        - low * _reference(1.3, dim, 0.5, hurst)
    ) / (up - low)
    result = _value(1.3, dim, 2.0, hurst, len_low=0.5)
    assert result == pytest.approx(expected, rel=1e-6)


def test_default_len_low_is_zero():
    # omitting len_low must equal len_low = 0.0
    assert _value(0.7, 2, 1.5, 0.4) == pytest.approx(
        _value(0.7, 2, 1.5, 0.4, len_low=0.0), rel=1e-12
    )


# LOOKS WRONG: the Returns section says "spectral density of the TPLExponential model", I would expect "TPLGaussian", because the function name and summary both refer to the Gaussian model.
