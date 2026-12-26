import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class GaussCor(CovModel):
    """Model with a Gaussian correlation, rho(h) = exp(-h^2)."""

    def cor(self, h):
        return np.exp(-np.array(h, dtype=np.double) ** 2)


class ExpCor(CovModel):
    """Model with an exponential correlation, rho(h) = exp(-h)."""

    def cor(self, h):
        return np.exp(-np.abs(np.array(h, dtype=np.double)))


MODELS = [GaussCor, ExpCor]
DIMS = [1, 2, 3]
KS = [0.2, 0.7, 1.5]


def density(model, k):
    """Evaluate the spectral density at a scalar k and return a float."""
    return np.asarray(model.spectral_density(k), dtype=float).item()


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("k", KS)
def test_spectral_density_is_spectrum_divided_by_var(cls, dim, k):
    model = cls(dim=dim, var=2.5, len_scale=1.3)
    spectrum = np.asarray(model.spectrum(k), dtype=float).item()
    # documented: S_tilde(k) = S(k) / var = S(k) / 2.5
    expected = spectrum / 2.5
    assert density(model, k) == pytest.approx(expected, rel=1e-10, abs=1e-14)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("k", KS)
def test_spectral_density_does_not_depend_on_var(cls, dim, k):
    unit = cls(dim=dim, var=1.0, len_scale=1.3)
    scaled = cls(dim=dim, var=7.0, len_scale=1.3)
    # S is the transform of var * rho, so S / var = (7 * S_unit) / 7 = S_unit
    expected = density(unit, k)
    assert density(scaled, k) == pytest.approx(expected, rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
def test_spectral_density_excludes_nugget(cls, dim):
    without = cls(dim=dim, var=2.0, len_scale=1.3, nugget=0.0)
    with_nugget = cls(dim=dim, var=2.0, len_scale=1.3, nugget=5.0)
    # var excludes the nugget, and a jump at the single point r=0
    # adds nothing to a Fourier integral
    expected = density(without, 0.7)
    assert density(with_nugget, 0.7) == pytest.approx(
        expected, rel=1e-8, abs=1e-12
    )


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("k", KS)
def test_spectral_density_len_scale_scaling(cls, dim, k):
    base = cls(dim=dim, len_scale=1.0)
    wide = cls(dim=dim, len_scale=2.0)
    # Fourier scaling in dim dimensions, for any normalisation:
    # S_tilde(k; l=2) = 2**dim * S_tilde(2 * k; l=1)
    expected = 2.0**dim * density(base, 2.0 * k)
    assert density(wide, k) == pytest.approx(expected, rel=1e-3, abs=1e-7)


@pytest.mark.parametrize("dim", DIMS)
def test_spectral_density_uses_rescaled_length(dim):
    plain = GaussCor(dim=dim, len_scale=1.0)
    rescaled = GaussCor(dim=dim, len_scale=3.0, rescale=3.0)
    # rescale divides the length scale: 3.0 / 3.0 = 1.0
    expected = density(plain, 0.7)
    assert density(rescaled, 0.7) == pytest.approx(
        expected, rel=1e-8, abs=1e-12
    )


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("k", KS)
def test_spectral_density_is_positive_for_valid_covariance(cls, dim, k):
    model = cls(dim=dim, var=2.0, len_scale=1.0)
    # Bochner: these Gaussian and exponential correlations have a
    # positive spectral density in 1, 2 and 3 dimensions
    assert density(model, k) > 0.0


# NOT SETTLED: the Fourier transform behind S(k) is not defined; what normalisation does it use, and is k an angular wavenumber (exp(-i k.r)) or an ordinary frequency (exp(-2 pi i k.r))?
# NOT SETTLED: k is only a radius, so for an anisotropic model is the density that of the isotropic model with the main length scale, or is it rescaled by the anisotropy ratios?
