import numpy as np
import pytest

from gstools import Exponential, Gaussian
from gstools.covmodel.base import SumModel


def make_sum(**kwargs):
    return SumModel(
        Gaussian(dim=3, var=1.0, len_scale=2.0, **kwargs),
        Exponential(dim=3, var=3.0, len_scale=6.0, **kwargs),
    )


def test_check_accepts_consistent_models():
    model = make_sum()
    model.check()


def test_check_accepts_matching_anisotropy_and_rotation():
    model = make_sum(anis=[0.5, 0.25], angles=[0.1, 0.2, 0.3])
    model.check()


def test_check_accepts_matching_latlon_and_geo_scale():
    model = SumModel(
        Gaussian(latlon=True, geo_scale=6371.0),
        Exponential(latlon=True, geo_scale=6371.0),
    )
    model.check()


def test_check_accepts_matching_temporal_models():
    model = SumModel(
        Gaussian(temporal=True, spatial_dim=2),
        Exponential(temporal=True, spatial_dim=2),
    )
    model.check()


def test_check_accepts_empty_sum():
    # an empty sum is documented as a pure nugget model
    model = SumModel(nugget=2.0)
    model.check()


def test_check_does_not_change_parameters():
    model = make_sum(anis=[0.5, 0.25], angles=[0.1, 0.2, 0.3])
    model.check()
    # total variance: 1 + 3 = 4
    assert model.var == pytest.approx(4.0)
    # variance-weighted length scale: (1 * 2 + 3 * 6) / 4 = 5
    assert model.len_scale == pytest.approx(5.0)
    # sub-model values stay as given
    np.testing.assert_allclose([m.var for m in model.models], [1.0, 3.0])
    np.testing.assert_allclose([m.len_scale for m in model.models], [2.0, 6.0])
    np.testing.assert_allclose(model.anis, [0.5, 0.25])
    np.testing.assert_allclose(model.angles, [0.1, 0.2, 0.3])


@pytest.mark.parametrize("index", [0, 1])
def test_check_rejects_sub_model_with_changed_anis(index):
    model = make_sum()
    model.check()
    model.models[index].anis = [0.5, 0.25]
    with pytest.raises(Exception):
        model.check()


@pytest.mark.parametrize("index", [0, 1])
def test_check_rejects_sub_model_with_changed_angles(index):
    model = make_sum()
    model.check()
    model.models[index].angles = [0.1, 0.2, 0.3]
    with pytest.raises(Exception):
        model.check()


def test_check_requirement_mismatched_anis_is_rejected():
    with pytest.raises(Exception):
        SumModel(Gaussian(dim=3), Exponential(dim=3, anis=[0.5, 0.25])).check()


def test_check_requirement_mismatched_angles_is_rejected():
    with pytest.raises(Exception):
        SumModel(
            Gaussian(dim=3), Exponential(dim=3, angles=[0.1, 0.2, 0.3])
        ).check()


def test_check_requirement_mismatched_latlon_is_rejected():
    with pytest.raises(Exception):
        SumModel(Gaussian(latlon=True), Exponential(dim=3)).check()


def test_check_requirement_mismatched_temporal_is_rejected():
    # both have model dimension 3, only the temporal setting differs
    with pytest.raises(Exception):
        SumModel(
            Gaussian(temporal=True, spatial_dim=2), Exponential(dim=3)
        ).check()


def test_check_requirement_mismatched_geo_scale_is_rejected():
    with pytest.raises(Exception):
        SumModel(
            Gaussian(latlon=True, geo_scale=6371.0),
            Exponential(latlon=True, geo_scale=1.0),
        ).check()


# LOOKS WRONG: "var_<i> and length_scale_<i> ... should preferably be set by vars and length_scales", I would expect len_scale_<i> and len_scales, because the documented parameter is len_scales.
# LOOKS WRONG: anis "will be ignored, if multiple len_scales are given", I would expect multiple values in len_scale, because len_scales holds one length per sub-model, not per direction.
# LOOKS WRONG: the sum's length scale is a "variance-weighted sum" of length scales, I would expect a variance-weighted mean (weights var_i / var), because unnormalised weights would make it scale with the variance.
# LOOKS WRONG: anis_bounds is described as "Bounds for the nugget", I would expect bounds for the anisotropy ratios, because nugget_bounds already covers the nugget.
# NOT SETTLED: if a contained model is changed after construction (for example given a nonzero nugget), should check() raise an error or reset the value, and which changes count as inconsistent?
