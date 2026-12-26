import numpy as np
import pytest

from gstools.covmodel.models import Exponential

# Correlation from the documented variogram: rho(r) = exp(-s*r/l), s = 1.
# Let a = l/s and x = k*a, where k is the angular wave number
# (the GSTools Fourier convention: rho(r) = int exp(i k.r) S(k) d^n k).
# The radial pdf is (surface of the sphere with radius k) * S(k):
#   dim 1: S = a / (pi (1+x^2)),          cdf = (2/pi) atan(x)
#   dim 2: S = a^2 / (2 pi (1+x^2)^1.5),  cdf = 1 - 1/sqrt(1+x^2)
#   dim 3: S = a^3 / (pi^2 (1+x^2)^2),    cdf = (2/pi) (atan(x) - x/(1+x^2))


def expected_cdf(dim, x):
    x = np.asarray(x, dtype=float)
    if dim == 1:
        return 2.0 / np.pi * np.arctan(x)
    if dim == 2:
        return 1.0 - 1.0 / np.sqrt(1.0 + x**2)
    return 2.0 / np.pi * (np.arctan(x) - x / (1.0 + x**2))


@pytest.mark.parametrize(
    "dim, k, expected",
    [
        # (2/pi)*atan(1) = (2/pi)*(pi/4) = 0.5
        (1, 1.0, 0.5),
        # (2/pi)*atan(sqrt 3) = (2/pi)*(pi/3) = 2/3
        (1, np.sqrt(3.0), 2.0 / 3.0),
        # 1 - 1/sqrt(2) = 0.29289...
        (2, 1.0, 1.0 - 1.0 / np.sqrt(2.0)),
        # 1 - 1/sqrt(1+3) = 0.5
        (2, np.sqrt(3.0), 0.5),
        # (2/pi)*(pi/4 - 1/2) = 0.5 - 1/pi = 0.18169...
        (3, 1.0, 0.5 - 1.0 / np.pi),
        # (2/pi)*(pi/3 - sqrt(3)/4) = 2/3 - sqrt(3)/(2 pi) = 0.39100...
        (3, np.sqrt(3.0), 2.0 / 3.0 - np.sqrt(3.0) / (2.0 * np.pi)),
    ],
)
def test_cdf_known_values(dim, k, expected):
    model = Exponential(dim=dim, len_scale=1.0)
    assert model.spectral_rad_cdf(k) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_array_input(dim):
    k = np.array([0.1, 0.5, 1.0, 2.0, 10.0])
    model = Exponential(dim=dim, len_scale=2.5)
    result = np.asarray(model.spectral_rad_cdf(k))
    assert result.shape == k.shape
    # x = k * l = 2.5 k, inserted in the closed forms above
    np.testing.assert_allclose(result, expected_cdf(dim, 2.5 * k), rtol=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_uses_rescale_factor(dim):
    model = Exponential(dim=dim, len_scale=4.0, rescale=2.0)
    # a = l/s = 4/2 = 2, so k = 0.5 gives x = 1
    # dim 1: 0.5; dim 2: 1 - 1/sqrt(2); dim 3: 0.5 - 1/pi
    assert model.spectral_rad_cdf(0.5) == pytest.approx(
        expected_cdf(dim, 1.0), rel=1e-6
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_independent_of_variance_and_nugget(dim):
    model = Exponential(dim=dim, var=7.0, nugget=3.0, len_scale=2.0)
    # normalized spectrum: x = 0.5 * 2 = 1, var and nugget do not enter
    assert model.spectral_rad_cdf(0.5) == pytest.approx(
        expected_cdf(dim, 1.0), rel=1e-6
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_limits(dim):
    model = Exponential(dim=dim, len_scale=1.0)
    # no probability mass below radius 0
    assert model.spectral_rad_cdf(0.0) == pytest.approx(0.0, abs=1e-12)
    # total mass is 1; the remaining tail at x = 1e8 is at most 4/(pi x) ~ 1.3e-8
    assert model.spectral_rad_cdf(1e8) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_monotonic_and_bounded(dim):
    model = Exponential(dim=dim, len_scale=3.0)
    result = np.asarray(model.spectral_rad_cdf(np.linspace(0.0, 50.0, 501)))
    assert np.all(result >= -1e-12)
    assert np.all(result <= 1.0 + 1e-12)
    assert np.all(np.diff(result) > 0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cdf_small_radius_behaviour(dim):
    model = Exponential(dim=dim, len_scale=1.0)
    k = 1e-2
    # leading Taylor terms of the closed forms:
    # dim 1: 2x/pi; dim 2: x^2/2; dim 3: (2/pi)*(2 x^3/3) = 4 x^3/(3 pi)
    leading = {1: 2 * k / np.pi, 2: k**2 / 2, 3: 4 * k**3 / (3 * np.pi)}
    assert model.spectral_rad_cdf(k) == pytest.approx(leading[dim], rel=1e-3)
