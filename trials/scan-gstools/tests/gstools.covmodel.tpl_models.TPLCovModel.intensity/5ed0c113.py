import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLCovModel

# Documented relation: intensity_scaling is the "scaling of intensity to
# result in variance", so var = intensity * intensity_scaling.


@pytest.mark.parametrize("var", [0.25, 1.0, 2.5, 100.0])
def test_intensity_times_scaling_gives_variance(var):
    model = TPLCovModel(var=var)
    # expected: intensity * intensity_scaling = var (the constructor value)
    assert model.intensity * model.intensity_scaling == pytest.approx(var)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("len_scale", [0.1, 1.0, 25.0])
def test_intensity_is_variance_divided_by_scaling(dim, len_scale):
    model = TPLCovModel(dim=dim, var=3.0, len_scale=len_scale)
    # expected: intensity = var / intensity_scaling = 3.0 / intensity_scaling
    expected = 3.0 / model.intensity_scaling
    assert model.intensity == pytest.approx(expected)


def test_intensity_default_variance():
    model = TPLCovModel()
    # expected: default var = 1.0, so intensity = 1.0 / intensity_scaling
    expected = 1.0 / model.intensity_scaling
    assert model.intensity == pytest.approx(expected)


def test_intensity_is_proportional_to_variance():
    base = TPLCovModel(var=2.0, len_scale=5.0)
    scaled = TPLCovModel(var=8.0, len_scale=5.0)
    # expected: same scaling, so intensity ratio = 8.0 / 2.0 = 4.0
    assert scaled.intensity == pytest.approx(4.0 * base.intensity)


def test_intensity_excludes_nugget():
    model = TPLCovModel(var=2.0, nugget=5.0)
    # expected: the nugget is not part of var, so
    # intensity * intensity_scaling = 2.0 (not 2.0 + 5.0 = 7.0)
    assert model.intensity * model.intensity_scaling == pytest.approx(2.0)


def test_intensity_is_a_finite_scalar():
    model = TPLCovModel(var=1.5, len_scale=2.0)
    # expected: documented as a float, so a single finite real number
    assert np.ndim(model.intensity) == 0
    assert np.isfinite(model.intensity)


# NOT SETTLED: "Intensity of variation" and "Scaling of Intensity" give no formula, so only their relation to var is tested; what is intensity_scaling as a function of the length scales, rescaling and any optional arguments?
