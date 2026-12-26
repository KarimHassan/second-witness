import math

import numpy as np
import pytest

from gstools.covmodel.models import Gaussian

# Derivation used for all expected values.
# Correlation from the variogram: rho(r) = exp(-(a*r)^2), a = s/len_scale,
# with s = sqrt(pi)/2 by default.
# Fourier transform with angular wave number k: each wave vector component is
# normal with mean 0 and variance 2*a^2.
# 1D: |k| is half-normal, CDF = erf(k/(2a)), so ppf(u) = 2a*erfinv(u).
# 2D: |k| is Rayleigh, CDF = 1-exp(-k^2/(4a^2)), so ppf(u) = 2a*sqrt(-ln(1-u)).
# With the default s: 2a = sqrt(pi)/len_scale.

SQRT_PI = math.sqrt(math.pi)
U = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])


def ppf(model, u):
    return np.asarray(model.spectral_rad_ppf(u), dtype=float)


@pytest.mark.parametrize("len_scale", [0.2, 1.0, 7.5])
def test_ppf_1d_inverts_analytic_cdf(len_scale):
    k = ppf(Gaussian(dim=1, len_scale=len_scale), U)
    assert k.shape == U.shape
    assert np.all(k >= 0)
    # erf(k/(2a)) = erf(k*len_scale/sqrt(pi)) must give back u
    cdf = [math.erf(x * len_scale / SQRT_PI) for x in k]
    np.testing.assert_allclose(cdf, U, rtol=1e-8)


def test_ppf_1d_reference_values():
    u = np.array([0.1, 0.5, 0.9])
    # sqrt(pi)/2 * erfinv(u), with len_scale = 2
    expected = SQRT_PI / 2 * np.array(
        [
            0.08885599049425769,  # erfinv(0.1)
            0.4769362762044699,  # erfinv(0.5)
            1.1630871536766743,  # erfinv(0.9)
        ]
    )
    np.testing.assert_allclose(
        ppf(Gaussian(dim=1, len_scale=2.0), u), expected, rtol=1e-8
    )


@pytest.mark.parametrize("len_scale", [0.2, 1.0, 7.5])
def test_ppf_2d_closed_form(len_scale):
    k = ppf(Gaussian(dim=2, len_scale=len_scale), U)
    # sqrt(pi)/len_scale * sqrt(-ln(1-u))
    expected = SQRT_PI / len_scale * np.sqrt(-np.log(1 - U))
    assert k.shape == U.shape
    np.testing.assert_allclose(k, expected, rtol=1e-8)


def test_ppf_2d_median():
    # sqrt(pi)/1 * sqrt(ln 2) = 1.7724538509 * 0.8325546112 = 1.4756646266
    k = ppf(Gaussian(dim=2, len_scale=1.0), 0.5)
    np.testing.assert_allclose(k, 1.4756646266, rtol=1e-8)


@pytest.mark.parametrize("dim", [1, 2])
def test_ppf_at_zero_is_zero(dim):
    # CDF(0) = 0, so ppf(0) = 0
    np.testing.assert_allclose(ppf(Gaussian(dim=dim), 0.0), 0.0, atol=1e-12)


@pytest.mark.parametrize("dim", [1, 2])
def test_ppf_is_strictly_increasing(dim):
    u = np.linspace(0.001, 0.999, 500)
    assert np.all(np.diff(ppf(Gaussian(dim=dim, len_scale=3.0), u)) > 0)


@pytest.mark.parametrize("dim", [1, 2])
def test_ppf_is_independent_of_variance_and_nugget(dim):
    # the spectrum of the normalized correlation contains neither var nor nugget
    base = Gaussian(dim=dim, len_scale=2.0)
    other = Gaussian(dim=dim, len_scale=2.0, var=9.0, nugget=4.0)
    np.testing.assert_allclose(ppf(other, U), ppf(base, U), rtol=1e-12)


def test_ppf_uses_main_length_scale_under_anisotropy():
    model = Gaussian(dim=2, len_scale=2.0, anis=0.25, angles=0.7)
    # isotropic radial spectrum of the main length scale 2
    expected = SQRT_PI / 2 * np.sqrt(-np.log(1 - U))
    np.testing.assert_allclose(ppf(model, U), expected, rtol=1e-8)


def test_ppf_custom_rescale():
    model = Gaussian(dim=2, len_scale=4.0, rescale=1.0)
    # a = 1/4, so 2a = 0.5
    expected = 0.5 * np.sqrt(-np.log(1 - U))
    np.testing.assert_allclose(ppf(model, U), expected, rtol=1e-8)


def test_ppf_from_integral_scale():
    model = Gaussian(dim=2, integral_scale=4.0)
    # default s makes len_scale equal to the integral scale, so 2a = sqrt(pi)/4
    expected = SQRT_PI / 4 * np.sqrt(-np.log(1 - U))
    np.testing.assert_allclose(ppf(model, U), expected, rtol=1e-6)


@pytest.mark.parametrize("dim", [1, 2])
def test_ppf_round_trip_with_class_cdf(dim):
    model = Gaussian(dim=dim, len_scale=1.7)
    cdf = np.asarray(model.spectral_rad_cdf(ppf(model, U)), dtype=float)
    np.testing.assert_allclose(cdf, U, rtol=1e-8)


def test_ppf_1d_samples_reproduce_correlation():
    len_scale = 1.5
    n = 200000
    u = (np.arange(n) + 0.5) / n
    k = ppf(Gaussian(dim=1, len_scale=len_scale), u)
    for r in [0.3, 1.0, 2.5]:
        # E[cos(k*r)] = rho(r) = exp(-pi/4 * (r/len_scale)^2)
        expected = math.exp(-math.pi / 4 * (r / len_scale) ** 2)
        assert np.mean(np.cos(k * r)) == pytest.approx(expected, abs=1e-4)


def test_ppf_3d_gives_no_values():
    model = Gaussian(dim=3)
    # "Not defined for 3D": raising, None or NaN are all accepted
    try:
        result = model.spectral_rad_ppf(U)
    except Exception:
        return
    assert result is None or np.all(np.isnan(np.asarray(result, dtype=float)))


# LOOKS WRONG: "Not defined for 3D" for the ppf, I would expect "not implemented for 3D", because the 3D radial (Maxwell) CDF is strictly increasing and so has an inverse, though not an elementary one.
# NOT SETTLED: the Fourier convention for k is not stated (these tests assume angular wave number, radians per unit length), so is that intended rather than cycles per unit length?
