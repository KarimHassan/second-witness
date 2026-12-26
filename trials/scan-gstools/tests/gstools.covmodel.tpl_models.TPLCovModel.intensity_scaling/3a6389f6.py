import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLCovModel


def test_intensity_scaling_is_a_float():
    model = TPLCovModel(dim=3, var=2.0, len_scale=10.0)
    # documented type: float (np.float64 is a subclass of float)
    assert isinstance(model.intensity_scaling, float)


def test_intensity_scaling_is_finite_for_ordinary_input():
    model = TPLCovModel(dim=3, var=2.0, len_scale=10.0)
    # a factor that turns an intensity into the variance 2.0 must be finite
    assert np.isfinite(model.intensity_scaling)


@pytest.mark.parametrize("var", [0.25, 1.0, 2.5, 100.0])
def test_intensity_times_scaling_gives_variance(var):
    model = TPLCovModel(dim=3, var=var, len_scale=10.0)
    # intensity scaled by intensity_scaling results in the variance:
    # intensity * intensity_scaling = var
    assert model.intensity * model.intensity_scaling == pytest.approx(var)


@pytest.mark.parametrize("len_scale", [0.1, 1.0, 7.5, 250.0])
def test_scaled_intensity_gives_variance_for_various_len_scales(len_scale):
    model = TPLCovModel(dim=2, var=3.0, len_scale=len_scale)
    # intensity * intensity_scaling = var = 3.0 for every length scale
    assert model.intensity * model.intensity_scaling == pytest.approx(3.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_scaled_intensity_gives_variance_in_each_dimension(dim):
    model = TPLCovModel(dim=dim, var=1.7, len_scale=4.0)
    # intensity * intensity_scaling = var = 1.7 in every dimension
    assert model.intensity * model.intensity_scaling == pytest.approx(1.7)


@pytest.mark.parametrize("rescale", [0.5, 1.0, 3.0])
def test_scaled_intensity_gives_variance_with_rescale(rescale):
    model = TPLCovModel(dim=3, var=4.2, len_scale=5.0, rescale=rescale)
    # intensity * intensity_scaling = var = 4.2 for every rescale factor
    assert model.intensity * model.intensity_scaling == pytest.approx(4.2)


def test_scaled_intensity_excludes_nugget():
    model = TPLCovModel(dim=3, var=2.0, len_scale=5.0, nugget=0.8)
    # the nugget is not included in var, so the product is 2.0, not 2.0 + 0.8 = 2.8
    assert model.intensity * model.intensity_scaling == pytest.approx(2.0)


def test_scaled_intensity_follows_updated_parameters():
    model = TPLCovModel(dim=3, var=1.0, len_scale=2.0)
    model.len_scale = 20.0
    model.var = 6.0
    # after the update the variance is 6.0, so intensity * scaling = 6.0
    assert model.intensity * model.intensity_scaling == pytest.approx(6.0)


# NOT SETTLED: No formula is given for intensity_scaling, so only intensity * intensity_scaling = var is tested; how should it be calculated from the length scale truncations, the rescale factor and any exponent?
