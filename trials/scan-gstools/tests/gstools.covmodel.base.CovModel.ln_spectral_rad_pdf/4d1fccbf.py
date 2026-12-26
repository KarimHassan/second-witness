import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class GaussLike(CovModel):
    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


class ExpLike(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(np.asarray(h, dtype=float)))


@pytest.mark.parametrize("model_class", [GaussLike, ExpLike])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_is_natural_log_of_radial_spectral_density(model_class, dim):
    model = model_class(dim=dim, var=2.0, len_scale=1.5)
    r = np.array([0.1, 0.3, 0.7, 1.0, 1.8])
    density = np.asarray(model.spectral_rad_pdf(r))
    assert np.all(density > 0)
    result = np.asarray(model.ln_spectral_rad_pdf(r))
    assert result.shape == r.shape
    # expected: ln(density), the natural logarithm of the radial density
    np.testing.assert_allclose(result, np.log(density), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_scalar_input(dim):
    model = GaussLike(dim=dim)
    result = np.asarray(model.ln_spectral_rad_pdf(0.8))
    assert result.size == 1
    # expected: ln(radial density at 0.8)
    expected = np.log(np.asarray(model.spectral_rad_pdf(0.8)))
    np.testing.assert_allclose(result.ravel(), expected.ravel(), rtol=1e-10)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_exponential_of_result_integrates_to_one(dim):
    model = GaussLike(dim=dim, len_scale=1.0)
    step = 0.02
    # midpoints of 350 cells covering [0, 7]
    r = step * (np.arange(350) + 0.5)
    density = np.exp(model.ln_spectral_rad_pdf(r))
    # a probability density over the radius has total mass 1
    assert np.sum(density) * step == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("model_class", [GaussLike, ExpLike])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_length_scale_rescales_density(model_class, dim):
    short = model_class(dim=dim, len_scale=1.0)
    long = model_class(dim=dim, len_scale=2.0)
    r = np.array([0.2, 0.5, 1.0, 1.5])
    # correlation rho(x / 2) has radial density p_2(r) = 2 * p_1(2 * r)
    # so ln p_2(r) = ln(2) + ln p_1(2 * r)
    expected = np.log(2.0) + np.asarray(short.ln_spectral_rad_pdf(2.0 * r))
    np.testing.assert_allclose(
        long.ln_spectral_rad_pdf(r), expected, rtol=0, atol=1e-3
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_independent_of_variance_and_nugget(dim):
    plain = GaussLike(dim=dim, var=1.0, nugget=0.0)
    scaled = GaussLike(dim=dim, var=7.0, nugget=0.5)
    r = np.array([0.2, 0.9, 2.0])
    # a normalised density depends on the correlation shape, not on var or nugget
    np.testing.assert_allclose(
        scaled.ln_spectral_rad_pdf(r),
        plain.ln_spectral_rad_pdf(r),
        rtol=0,
        atol=1e-10,
    )


# NOT SETTLED: the Fourier convention and unit of r are not stated, so should r be an angular wavenumber (radians per length) or a frequency (cycles per length)?
