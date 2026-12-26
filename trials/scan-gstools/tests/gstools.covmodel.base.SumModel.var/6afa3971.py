import numpy as np
import pytest

from gstools import KM_SCALE, Exponential, Gaussian, Stable
from gstools.covmodel.base import SumModel


def make_pair(**kwargs):
    first = Gaussian(var=1.0, len_scale=2.0, **kwargs)
    second = Exponential(var=3.0, len_scale=10.0, **kwargs)
    return first, second


def test_total_variance_is_sum_of_sub_variances():
    model = SumModel(*make_pair())
    assert model.size == 2
    assert np.allclose(model.vars, [1.0, 3.0])
    assert model.var == pytest.approx(4.0)  # 1 + 3


def test_len_scale_is_variance_weighted():
    model = SumModel(*make_pair())
    assert np.allclose(model.len_scales, [2.0, 10.0])
    assert np.allclose(model.ratios, [0.25, 0.75])  # 1/4, 3/4
    assert model.len_scale == pytest.approx(8.0)  # 0.25*2 + 0.75*10


def test_integral_scale_is_variance_weighted():
    first, second = make_pair()
    # 1/4 * first + 3/4 * second
    expected = 0.25 * first.integral_scale + 0.75 * second.integral_scale
    model = SumModel(*make_pair())
    assert model.integral_scale == pytest.approx(expected, rel=1e-5)


def test_covariance_and_variogram_are_sums():
    first, second = make_pair()
    r = np.array([0.5, 2.0, 7.0])
    expected_cov = first.covariance(r) + second.covariance(r)
    model = SumModel(*make_pair(), nugget=0.5)
    assert np.allclose(model.covariance(r), expected_cov)
    # total var 1 + 3 = 4, nugget 0.5
    assert np.allclose(model.variogram(r), 4.0 + 0.5 - expected_cov)


def test_sub_nuggets_are_zero_and_default_nugget_is_zero():
    model = SumModel(Gaussian(nugget=1.0), Exponential(nugget=2.0))
    assert model.nugget == pytest.approx(0.0)
    assert all(sub.nugget == 0.0 for sub in model.models)


def test_own_nugget_is_used():
    model = SumModel(Gaussian(nugget=1.0), Exponential(nugget=2.0), nugget=0.3)
    assert model.nugget == pytest.approx(0.3)
    assert all(sub.nugget == 0.0 for sub in model.models)
    assert model.sill == pytest.approx(2.3)  # var 1 + 1, plus nugget 0.3


def test_model_classes_are_accepted():
    model = SumModel(Gaussian, Exponential)
    assert model.size == 2
    assert model.dim == 3
    assert model.var == pytest.approx(sum(model.vars))


def test_empty_sum_is_pure_nugget():
    model = SumModel(nugget=0.7)
    assert model.size == 0
    assert model.dim == 3
    assert model.var == pytest.approx(0.0)
    # no correlated part, so the variogram is the nugget for r > 0
    assert np.allclose(model.variogram(np.array([0.1, 1.0, 10.0])), 0.7)


def test_rescale_is_one():
    assert SumModel(*make_pair()).rescale == pytest.approx(1.0)


def test_dim_is_taken_from_first_model():
    model = SumModel(Gaussian(dim=2), Exponential(dim=2))
    assert model.dim == 2


def test_vars_and_len_scales_reset_sub_models():
    model = SumModel(*make_pair(), vars=[2.0, 2.0], len_scales=[4.0, 6.0])
    assert np.allclose(model.vars, [2.0, 2.0])
    assert np.allclose(model.len_scales, [4.0, 6.0])
    assert model.var == pytest.approx(4.0)  # 2 + 2
    assert model.len_scale == pytest.approx(5.0)  # 0.5*4 + 0.5*6


def test_total_var_scales_sub_variances_evenly():
    model = SumModel(*make_pair(), var=10.0)
    assert np.allclose(model.vars, [2.5, 7.5])  # [1, 3] * 10/4
    assert model.var == pytest.approx(10.0)


def test_total_len_scale_scales_sub_len_scales_evenly():
    model = SumModel(*make_pair(), len_scale=4.0)
    assert np.allclose(model.len_scales, [1.0, 5.0])  # [2, 10] * 4/8
    assert model.len_scale == pytest.approx(4.0)


def test_indexed_var_argument():
    model = SumModel(*make_pair(), var_1=7.0)
    assert np.allclose(model.vars, [1.0, 7.0])
    assert model.var == pytest.approx(8.0)  # 1 + 7


def test_optional_arguments_get_index():
    model = SumModel(Gaussian(), Stable(alpha=1.2))
    assert "alpha_1" in model.opt_arg
    assert model.alpha_1 == pytest.approx(1.2)


def test_indexed_optional_argument_can_be_set():
    model = SumModel(Gaussian(), Stable(alpha=1.2), alpha_1=0.8)
    assert model.alpha_1 == pytest.approx(0.8)


def test_integral_scale_argument_is_matched_and_overrides_len_scale():
    model = SumModel(*make_pair(), len_scale=100.0, integral_scale=5.0)
    assert model.integral_scale == pytest.approx(5.0, rel=1e-5)


def test_multiple_len_scales_define_anisotropy():
    model = SumModel(*make_pair(), len_scale=[10.0, 5.0, 2.0], anis=0.9)
    assert model.len_scale == pytest.approx(10.0)
    assert np.allclose(model.anis, [0.5, 0.2])  # 5/10, 2/10


def test_single_anis_value_in_3d():
    model = SumModel(anis=0.5)
    assert np.allclose(model.anis, [1.0, 0.5])  # e_y = 1, e_z = 0.5


def test_anis_and_angles_default_to_first_model():
    model = SumModel(*make_pair(dim=2, anis=0.5, angles=0.3))
    assert np.allclose(model.anis, [0.5])
    assert np.allclose(model.angles, [0.3])


@pytest.mark.parametrize(
    "first_kw, second_kw",
    [
        ({"dim": 2, "anis": 0.5}, {"dim": 2, "anis": 0.8}),
        ({"dim": 2, "angles": 0.1}, {"dim": 2, "angles": 0.7}),
        ({"temporal": True, "spatial_dim": 2}, {"dim": 3}),
        ({"latlon": True}, {}),
        ({"latlon": True, "geo_scale": KM_SCALE}, {"latlon": True}),
    ],
)
def test_mismatching_models_are_rejected(first_kw, second_kw):
    with pytest.raises(Exception):
        SumModel(Gaussian(**first_kw), Exponential(**second_kw))


def test_latlon_config_is_taken_from_first_model():
    model = SumModel(*make_pair(latlon=True, geo_scale=KM_SCALE))
    assert model.latlon
    assert model.dim == 3
    assert model.geo_scale == pytest.approx(KM_SCALE)
    assert np.allclose(model.anis, [1.0, 1.0])


def test_temporal_config_is_taken_from_first_model():
    model = SumModel(*make_pair(temporal=True, spatial_dim=2))
    assert model.temporal
    assert model.dim == 3  # 2 spatial + 1 time
    assert model.spatial_dim == 2


def test_spatial_dim_with_temporal():
    model = SumModel(temporal=True, spatial_dim=2)
    assert model.dim == 3  # 2 + 1
    assert model.field_dim == 3
    assert model.spatial_dim == 2


# LOOKS WRONG: `**opt_arg` names `length_scale_<i>` and `length_scales`, I would expect `len_scale_<i>` and `len_scales`, because the documented parameter and properties use `len_scale`.
# LOOKS WRONG: the sum length scale is called a "variance-weighted sum", I would expect "variance-ratio-weighted sum (weighted mean)", because weighting by raw variances would contradict the stated integral scale relation.

# NOT SETTLED: an explicit `anis`, `angles`, `latlon`, `temporal` or `geo_scale` that differs from the given model instances may override them or be rejected; which should happen?
