import numpy as np
import pytest

from gstools.covmodel.base import CovModel


# Concrete models with known analytic Fourier transforms.
# h is the distance divided by the rescaled length scale (len_scale / rescale).
class Exp(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(h))


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-(h**2))


K = np.array([0.3, 0.7, 1.0, 2.0])


def exp_spectrum(k, dim, var, length):
    # S(k) = (2 pi)^-n * integral of var*exp(-r/l)*exp(i k.r) d^n r
    q = 1.0 + (k * length) ** 2
    if dim == 1:
        # (1/(2 pi)) * 2 l / q = l / (pi q)
        return var * length / (np.pi * q)
    if dim == 2:
        # (1/(4 pi^2)) * 2 pi l^2 / q^1.5 = l^2 / (2 pi q^1.5)
        return var * length**2 / (2 * np.pi * q**1.5)
    # (1/(8 pi^3)) * 8 pi l^3 / q^2 = l^3 / (pi^2 q^2)
    return var * length**3 / (np.pi**2 * q**2)


def gau_spectrum(k, dim, var, length):
    # (2 pi)^-n * var * (sqrt(pi) l)^n * exp(-(k l)^2 / 4)
    # = var * (l / (2 sqrt(pi)))^n * exp(-(k l)^2 / 4)
    return var * (length / (2 * np.sqrt(np.pi))) ** dim * np.exp(
        -((k * length) ** 2) / 4
    )


@pytest.mark.parametrize(
    "dim, expected",
    [
        (1, 0.293825),  # 2*1.5 / (pi*(1+1.5^2)) = 3 / (pi*3.25)
        (2, 0.122237),  # 2*2.25 / (2 pi*3.25^1.5) = 4.5 / 36.814
        (3, 0.064750),  # 2*3.375 / (pi^2*3.25^2) = 6.75 / 104.248
    ],
)
def test_exponential_single_value(dim, expected):
    model = Exp(dim=dim, var=2.0, len_scale=1.5)
    result = np.squeeze(model.spectrum(1.0))
    assert result == pytest.approx(expected, rel=1e-2)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_exponential_array(dim):
    model = Exp(dim=dim, var=2.0, len_scale=1.5)
    result = model.spectrum(K)
    assert np.shape(result) == K.shape
    # closed forms derived in exp_spectrum
    np.testing.assert_allclose(
        result, exp_spectrum(K, dim, 2.0, 1.5), rtol=1e-2
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_gaussian_array(dim):
    model = Gau(dim=dim, var=2.0, len_scale=1.5)
    # closed form derived in gau_spectrum
    np.testing.assert_allclose(
        model.spectrum(K), gau_spectrum(K, dim, 2.0, 1.5), rtol=1e-2
    )


def test_variance_scales_linearly():
    low = Exp(dim=3, var=1.0, len_scale=1.0).spectrum(K)
    high = Exp(dim=3, var=5.0, len_scale=1.0).spectrum(K)
    # C(r) is proportional to var, so S(k) is too: ratio = 5/1 = 5
    np.testing.assert_allclose(high, 5.0 * low, rtol=1e-6)


def test_nugget_not_part_of_spectrum():
    model = Exp(dim=3, var=2.0, len_scale=1.5, nugget=0.8)
    # var excludes the nugget, so the result is that of var=2, l=1.5
    np.testing.assert_allclose(
        model.spectrum(K), exp_spectrum(K, 3, 2.0, 1.5), rtol=1e-2
    )


def test_rescale_divides_length_scale():
    model = Exp(dim=2, var=1.0, len_scale=3.0, rescale=2.0)
    # effective length = 3 / 2 = 1.5
    np.testing.assert_allclose(
        model.spectrum(K), exp_spectrum(K, 2, 1.0, 1.5), rtol=1e-2
    )


def test_temporal_dimension_counts_in_n():
    model = Exp(spatial_dim=2, temporal=True, var=1.0, len_scale=1.0)
    # n = 2 spatial + 1 time = 3, so S(1) = 1 / (pi^2 * 2^2) = 0.025330
    result = np.squeeze(model.spectrum(1.0))
    assert result == pytest.approx(0.025330, rel=1e-2)


# LOOKS WRONG: anis_bounds is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since the property is named for anis and nugget_bounds already exists.

# NOT SETTLED: spectrum takes only a radius k, so should an anisotropic model ignore anis, or include it (for example through a factor of the anisotropy ratios or a rescaled k)?
