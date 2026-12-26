import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class GaussianLike(CovModel):
    """Smooth user-defined model with a fast decaying spectrum."""

    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


def _integrate(y, x):
    # composite trapezoidal rule
    return np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("len_scale", [1.0, 2.0])
def test_radial_pdf_integrates_to_one(dim, len_scale):
    model = GaussianLike(dim=dim, len_scale=len_scale)
    # the spectrum of exp(-(x/l)^2) has decayed to nothing well before 12/l
    r = np.linspace(1e-6, 12.0 / len_scale, 4001)
    pdf = np.asarray(model.spectral_rad_pdf(r))
    # a probability density over the radius has total mass 1
    assert _integrate(pdf, r) == pytest.approx(1.0, abs=1e-2)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_radial_pdf_is_finite_and_non_negative(dim):
    model = GaussianLike(dim=dim, len_scale=1.5)
    r = np.linspace(0.01, 6.0, 300)
    pdf = np.asarray(model.spectral_rad_pdf(r))
    assert np.all(np.isfinite(pdf))
    # a density cannot be negative; 1e-6 allows for numerical noise
    assert np.all(pdf >= -1e-6)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_radial_pdf_returns_one_value_per_radius(dim):
    model = GaussianLike(dim=dim)
    r = np.array([0.1, 0.5, 1.0, 2.0])
    pdf = np.asarray(model.spectral_rad_pdf(r))
    # 4 radii in, 4 densities out
    assert pdf.shape == (4,)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_radial_pdf_array_matches_single_radii(dim):
    model = GaussianLike(dim=dim, len_scale=2.0)
    r = np.array([0.2, 0.7, 1.3])
    together = np.asarray(model.spectral_rad_pdf(r))
    # the density at a radius does not depend on the other radii requested
    single = np.array(
        [np.asarray(model.spectral_rad_pdf(x)).item() for x in r]
    )
    np.testing.assert_allclose(together, single, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_log_radial_density_matches_radial_density(dim):
    model = GaussianLike(dim=dim, len_scale=1.5)
    r = np.array([0.2, 0.5, 1.0, 2.0])
    pdf = np.asarray(model.spectral_rad_pdf(r))
    log_pdf = np.asarray(model.ln_spectral_rad_pdf(r))
    # documented as the log of the radial spectral density: exp(ln p) = p
    np.testing.assert_allclose(np.exp(log_pdf), pdf, rtol=1e-8, atol=1e-12)


# NOT SETTLED: "Radial spectral density" has no formula, Fourier convention or normalisation, so no pointwise values are tested; how is it computed from the spectral density and dimension, and what units does r have?
