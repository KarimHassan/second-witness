import numpy as np
import pytest
from scipy.integrate import quad

from gstools.tools.special import tpl_exp_spec_dens

# Definition used for the expected values:
#   TPLExponential with len_low = 0 is a power-law weighted superposition of
#   exponential modes exp(-r/lam), 0 < lam <= l = len_scale, with weight
#   2H * lam^(2H-1) / l^(2H), so that the correlation at r = 0 is 1.
#   The spectral density is the d-dimensional Fourier transform of that
#   correlation, normalized so that its integral over all k-space is 1.
#
# One exponential mode has the density
#   c_d * lam^d / (1 + (k*lam)^2)^((d+1)/2),
#   c_d = Gamma((d+1)/2) / pi^((d+1)/2),
#   c_1 = 1/pi, c_2 = 1/(2 pi), c_3 = 1/pi^2.
# Superposing the modes and setting t = lam/l, a = k*l gives
#   S(k) = c_d * l^d * 2H * int_0^1 t^(2H+d-1) / (1+a^2 t^2)^((d+1)/2) dt

C_D = {1: 1.0 / np.pi, 2: 1.0 / (2.0 * np.pi), 3: 1.0 / np.pi**2}

# surface area of the unit sphere in d dimensions (both directions for d=1)
AREA = {1: 2.0, 2: 2.0 * np.pi, 3: 4.0 * np.pi}


def _value(k, dim, len_scale, hurst, len_low=None):
    if len_low is None:
        res = tpl_exp_spec_dens(k, dim, len_scale, hurst)
    else:
        res = tpl_exp_spec_dens(k, dim, len_scale, hurst, len_low)
    return float(np.squeeze(res))


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("hurst", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("len_scale", [0.5, 1.0, 3.0])
def test_value_at_zero_wavenumber(dim, hurst, len_scale):
    # a = 0: int_0^1 t^(2H+d-1) dt = 1/(2H+d)
    # S(0) = c_d * l^d * 2H / (d+2H)
    expected = C_D[dim] * len_scale**dim * 2 * hurst / (dim + 2 * hurst)
    assert _value(0.0, dim, len_scale, hurst) == pytest.approx(
        expected, rel=1e-6
    )


@pytest.mark.parametrize("k", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("len_scale", [0.5, 2.0])
def test_closed_form_1d_hurst_half(k, len_scale):
    # d=1, H=0.5: int_0^1 t/(1+a^2 t^2) dt = ln(1+a^2) / (2 a^2)
    # S = (1/pi) * l * ln(1+a^2) / (2 a^2)
    a = k * len_scale
    expected = len_scale * np.log(1 + a**2) / (2 * np.pi * a**2)
    assert _value(k, 1, len_scale, 0.5) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("k", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("len_scale", [0.5, 2.0])
def test_closed_form_2d_hurst_half(k, len_scale):
    # d=2, H=0.5: int_0^1 t^2/(1+a^2 t^2)^(3/2) dt
    #           = (asinh(a) - a/sqrt(1+a^2)) / a^3
    # S = 1/(2 pi) * l^2 * integral
    a = k * len_scale
    integral = (np.arcsinh(a) - a / np.sqrt(1 + a**2)) / a**3
    expected = len_scale**2 * integral / (2 * np.pi)
    assert _value(k, 2, len_scale, 0.5) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("k", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("len_scale", [0.5, 2.0])
def test_closed_form_3d_hurst_half(k, len_scale):
    # d=3, H=0.5: int_0^1 t^3/(1+a^2 t^2)^2 dt
    #           = (ln(1+a^2) + 1/(1+a^2) - 1) / (2 a^4)
    # S = 1/pi^2 * l^3 * integral
    a = k * len_scale
    integral = (np.log(1 + a**2) + 1 / (1 + a**2) - 1) / (2 * a**4)
    expected = len_scale**3 * integral / np.pi**2
    assert _value(k, 3, len_scale, 0.5) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("hurst", [0.1, 0.3, 0.7, 0.9])
@pytest.mark.parametrize("k", [0.2, 1.5, 6.0])
def test_general_hurst_against_mode_superposition(dim, hurst, k):
    len_scale = 1.7
    a = k * len_scale
    # S = c_d * l^d * 2H * int_0^1 t^(2H+d-1) (1+a^2 t^2)^(-(d+1)/2) dt
    integral = quad(
        lambda t: t ** (2 * hurst + dim - 1)
        * (1 + (a * t) ** 2) ** (-(dim + 1) / 2),
        0.0,
        1.0,
        epsabs=0.0,
        epsrel=1e-11,
        limit=200,
    )[0]
    expected = C_D[dim] * len_scale**dim * 2 * hurst * integral
    assert _value(k, dim, len_scale, hurst) == pytest.approx(
        expected, rel=1e-6
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("hurst", [0.3, 0.5, 0.8])
@pytest.mark.parametrize("len_low", [0.0, 0.5])
def test_density_integrates_to_one(dim, hurst, len_low):
    def radial(k):
        return AREA[dim] * k ** (dim - 1) * _value(k, dim, 1.0, hurst, len_low)

    # total spectral mass equals the correlation at zero lag, which is 1
    head = quad(radial, 0.0, 1.0, limit=200)[0]
    # k = exp(u) resolves the slowly decaying tail; beyond u_max the tail
    # behaves like k^(-1-p), p = min(2H, 1), and is added analytically
    u_max = 12.0
    body = quad(
        lambda u: radial(np.exp(u)) * np.exp(u), 0.0, u_max, limit=200
    )[0]
    k_max = np.exp(u_max)
    power = min(2 * hurst, 1.0)
    # int_K^inf C k^(-1-p) dk = radial(K) * K / p
    tail = radial(k_max) * k_max / power
    # for H = 0.5 the tail carries a logarithm, hence the loose tolerance
    assert head + body + tail == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("len_low", [0.0, 0.4])
def test_length_rescaling(dim, len_low):
    k, len_scale, hurst, factor = 1.3, 0.9, 0.35, 2.5
    # stretching all lengths by c: S(k; c*l, c*l_low) = c^d * S(c*k; l, l_low)
    expected = factor**dim * _value(
        factor * k, dim, len_scale, hurst, len_low
    )
    result = _value(k, dim, factor * len_scale, hurst, factor * len_low)
    assert result == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_default_len_low_is_zero(dim):
    # documented default: len_low = 0.0
    assert _value(0.8, dim, 1.2, 0.6) == pytest.approx(
        _value(0.8, dim, 1.2, 0.6, 0.0), rel=1e-12
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_small_len_low_approaches_untruncated(dim):
    # the lower truncation vanishes continuously as len_low -> 0
    assert _value(0.8, dim, 1.2, 0.6, 1e-8) == pytest.approx(
        _value(0.8, dim, 1.2, 0.6), rel=1e-5
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("len_low", [0.0, 0.7])
def test_density_positive_and_decreasing(dim, len_low):
    # every exponential mode density is positive and decreases with k,
    # so any non-negative superposition of them does too
    values = np.array(
        [_value(k, dim, 1.5, 0.4, len_low) for k in [0.0, 0.1, 0.5, 2.0, 10.0]]
    )
    assert np.all(np.isfinite(values))
    assert np.all(values > 0)
    assert np.all(np.diff(values) < 0)


# NOT SETTLED: with len_low > 0, the docstring does not say whether the upper truncation is len_scale or len_low + len_scale; which upper cutoff defines the model?
