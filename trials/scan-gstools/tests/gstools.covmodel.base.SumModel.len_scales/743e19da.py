import numpy as np
import pytest

from gstools import Exponential, Gaussian
from gstools.covmodel.base import SumModel


def make_model(**kwargs):
    # variances 1 and 3, length scales 2 and 6
    return SumModel(
        Gaussian(var=1.0, len_scale=2.0),
        Exponential(var=3.0, len_scale=6.0),
        **kwargs,
    )


def test_len_scales_returns_list_of_sub_model_length_scales():
    result = make_model().len_scales
    assert isinstance(result, list)
    # one entry per sub-model, in the given order: 2, 6
    np.testing.assert_allclose(result, [2.0, 6.0])


def test_len_scales_follows_model_order():
    model = SumModel(
        Exponential(var=3.0, len_scale=6.0),
        Gaussian(var=1.0, len_scale=2.0),
    )
    # reversed input order gives 6, 2
    np.testing.assert_allclose(model.len_scales, [6.0, 2.0])


def test_len_scales_single_model():
    model = SumModel(Gaussian(len_scale=4.5))
    # the only sub-model has length scale 4.5
    np.testing.assert_allclose(model.len_scales, [4.5])


def test_len_scales_empty_sum():
    # a pure nugget model has no sub-models, so there are no length scales
    assert SumModel(nugget=1.0).len_scales == []


def test_len_scales_matches_sub_models():
    model = make_model()
    np.testing.assert_allclose(
        model.len_scales, [sub.len_scale for sub in model.models]
    )
    assert len(model.len_scales) == model.size


def test_len_scales_not_multiplied_by_rescale():
    model = SumModel(Gaussian(len_scale=2.0, rescale=3.0))
    # the main length scale stays 2, independent of the rescale factor 3
    np.testing.assert_allclose(model.len_scales, [2.0])


def test_len_scales_constructor_reset():
    model = make_model(len_scales=[3.0, 7.0])
    # present values 2, 6 are replaced by 3, 7
    np.testing.assert_allclose(model.len_scales, [3.0, 7.0])
    # total: (1*3 + 3*7) / (1 + 3) = 24 / 4 = 6
    assert model.len_scale == pytest.approx(6.0)


def test_len_scales_weighted_sum_gives_total():
    model = make_model()
    # ratios: 1/4, 3/4; total: 0.25*2 + 0.75*6 = 5
    assert model.len_scale == pytest.approx(5.0)
    assert np.dot(model.ratios, model.len_scales) == pytest.approx(5.0)


def test_len_scales_scaled_evenly_by_total_in_constructor():
    model = make_model(len_scale=10.0)
    # old total 5, new total 10, factor 2: [2*2, 6*2] = [4, 12]
    np.testing.assert_allclose(model.len_scales, [4.0, 12.0])


def test_len_scales_scaled_evenly_by_total_setter():
    model = make_model()
    model.len_scale = 2.5
    # old total 5, new total 2.5, factor 0.5: [2*0.5, 6*0.5] = [1, 3]
    np.testing.assert_allclose(model.len_scales, [1.0, 3.0])


def test_len_scales_unchanged_by_total_variance():
    model = make_model()
    model.var = 8.0
    # resetting the variance scales only variances: lengths stay 2, 6
    np.testing.assert_allclose(model.len_scales, [2.0, 6.0])


def test_len_scales_unchanged_by_vars_in_constructor():
    model = make_model(vars=[3.0, 1.0])
    # only variances are reset: lengths stay 2, 6
    np.testing.assert_allclose(model.len_scales, [2.0, 6.0])
    # total: (3*2 + 1*6) / 4 = 3
    assert model.len_scale == pytest.approx(3.0)


def test_len_scales_are_main_length_scales_for_anisotropic_models():
    model = SumModel(
        Gaussian(len_scale=[10.0, 5.0, 2.0]),
        Exponential(len_scale=[20.0, 10.0, 4.0]),
    )
    # both have anis [0.5, 0.2]; main (first axis) length scales are 10, 20
    np.testing.assert_allclose(model.len_scales, [10.0, 20.0])


# LOOKS WRONG: the `**opt_arg` text names `length_scale_<i>` and `length_scales`, but I would expect `len_scale_<i>` and `len_scales`, because the documented parameter and property are `len_scales`.
# LOOKS WRONG: the total length scale is called the "variance-weighted sum" of the length scales, but I would expect "variance-weighted mean" (sum(var_i * len_i) / var), because an unnormalized weighted sum would not match the stated integral-scale relation.
# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", but I would expect "Bounds for the anisotropy ratios", because the property is named for `anis` and `nugget_bounds` already covers the nugget.
