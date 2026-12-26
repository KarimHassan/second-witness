import math

import numpy as np
import pytest

from gstools.covmodel.models import Gaussian

# Derivation used for all expected values.
# Correlation from the documented variogram: rho(h) = exp(-(s*h/l)^2), s = sqrt(pi)/2.
# The Fourier convention is assumed to use angular wavenumbers, exp(i*k.h).
# The spectral density is then a centred normal in k, with per-component
# variance 2*s^2/l^2. The radius |k| is chi distributed with `dim` degrees of
# freedom. With x = r*l/(2*s):
#   dim 1: F(r) = erf(x)
#   dim 2: F(r) = 1 - exp(-x^2)
#   dim 3: F(r) = erf(x) - 2*x*exp(-x^2)/sqrt(pi)
# For the default s = sqrt(pi)/2 this gives x = r*l/sqrt(pi).


def expected_cdf(dim, x):
    if dim == 1:
        return math.erf(x)
    if dim == 2:
        return 1.0 - math.exp(-(x**2))
    return math.erf(x) - 2.0 * x * math.exp(-(x**2)) / math.sqrt(math.pi)


@pytest.mark.parametrize(
    "dim, expected",
    [
        # x = 1*2/sqrt(pi) = 1.128379; erf(x)
        (1, math.erf(2.0 / math.sqrt(math.pi))),
        # 1 - exp(-x^2), x^2 = 4/pi
        (2, 1.0 - math.exp(-4.0 / math.pi)),
        # erf(x) - 2*x*exp(-x^2)/sqrt(pi), with 2*x/sqrt(pi) = 4/pi
        (
            3,
            math.erf(2.0 / math.sqrt(math.pi))
            - 4.0 / math.pi * math.exp(-4.0 / math.pi),
        ),
    ],
)
def test_cdf_known_value(dim, expected):
    model = Gaussian(dim=dim, len_scale=2.0)
    assert model.spectral_rad_cdf(1.0) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("len_scale", [0.3, 1.0, 7.5])
def test_cdf_array_input(dim, len_scale):
    model = Gaussian(dim=dim, len_scale=len_scale)
    r = np.array([0.1, 0.5, 1.0, 2.0, 4.0]) / len_scale
    # x = r*l/sqrt(pi), inserted into the formula for the dimension
    expected = [expected_cdf(dim, v * len_scale / math.sqrt(math.pi)) for v in r]
    result = model.spectral_rad_cdf(r)
    assert np.shape(result) == r.shape
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_custom_rescale(dim):
    model = Gaussian(dim=dim, len_scale=3.0, rescale=2.0)
    # x = r*l/(2*s) = 0.8*3/(2*2) = 0.6
    assert model.spectral_rad_cdf(0.8) == pytest.approx(
        expected_cdf(dim, 0.6), rel=1e-10
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_independent_of_variance_and_nugget(dim):
    model = Gaussian(dim=dim, len_scale=2.0, var=5.0, nugget=1.5)
    # a normalised distribution: x = 1*2/sqrt(pi), with no var or nugget factor
    expected = expected_cdf(dim, 2.0 / math.sqrt(math.pi))
    assert model.spectral_rad_cdf(1.0) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_limits(dim):
    model = Gaussian(dim=dim, len_scale=2.0)
    # P(|k| <= 0) = 0
    assert model.spectral_rad_cdf(0.0) == pytest.approx(0.0, abs=1e-14)
    # x = 100*2/sqrt(pi) = 112.8, so the remaining tail is negligible and F = 1
    assert model.spectral_rad_cdf(100.0) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_is_monotone_and_bounded(dim):
    model = Gaussian(dim=dim, len_scale=1.7)
    result = np.asarray(model.spectral_rad_cdf(np.linspace(0.0, 10.0, 500)))
    assert np.all(np.diff(result) >= -1e-14)
    assert np.all(result >= -1e-14)
    assert np.all(result <= 1.0 + 1e-14)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_matches_integrated_radial_density(dim):
    len_scale = 1.4
    model = Gaussian(dim=dim, len_scale=len_scale)
    upper = 1.9
    k = np.linspace(0.0, upper, 20001)
    # per-component std: sqrt(2)*s/l = sqrt(pi/2)/l
    std = math.sqrt(math.pi / 2.0) / len_scale
    # chi pdf: k^(d-1)*exp(-k^2/(2 std^2)) / (2^(d/2-1)*Gamma(d/2)*std^d)
    norm = 2.0 ** (dim / 2.0 - 1.0) * math.gamma(dim / 2.0) * std**dim
    pdf = k ** (dim - 1) * np.exp(-(k**2) / (2.0 * std**2)) / norm
    # trapezoidal rule
    expected = np.sum((pdf[1:] + pdf[:-1]) * np.diff(k)) / 2.0
    assert model.spectral_rad_cdf(upper) == pytest.approx(expected, rel=1e-7)


# NOT SETTLED: the Fourier convention for the radial variable is not stated (these tests assume angular wavenumber, not cycles per unit length); which is meant by r?
# NOT SETTLED: the class accepts any dim, but the supported dimensions of this cdf are not stated; for dim > 3, should it return the chi cdf or be unsupported?
