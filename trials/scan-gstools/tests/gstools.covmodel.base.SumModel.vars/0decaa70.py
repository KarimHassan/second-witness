import numpy as np
import pytest

from gstools import Exponential, Gaussian, Matern
from gstools.covmodel.base import SumModel


def make_models():
    return (
        Gaussian(dim=2, var=2.0, len_scale=3.0),
        Exponential(dim=2, var=0.5, len_scale=7.0),
        Matern(dim=2, var=1.5, len_scale=2.0),
    )


def test_vars_returns_list():
    model = SumModel(*make_models())
    assert isinstance(model.vars, list)


def test_vars_lists_sub_model_variances_in_order():
    model = SumModel(*make_models())
    # variances of the given models, in the given order: 2.0, 0.5, 1.5
    np.testing.assert_allclose(model.vars, [2.0, 0.5, 1.5])


def test_vars_follows_model_order_when_reversed():
    model = SumModel(*make_models()[::-1])
    # reversed order of (2.0, 0.5, 1.5)
    np.testing.assert_allclose(model.vars, [1.5, 0.5, 2.0])


def test_vars_single_model():
    model = SumModel(Gaussian(var=4.0))
    # only one sub-model with variance 4.0
    np.testing.assert_allclose(model.vars, [4.0])


def test_vars_empty_sum():
    model = SumModel(nugget=1.0)
    # no sub-models, so no variances
    assert len(model.vars) == 0
    # sum of no variances = 0
    assert model.var == pytest.approx(0.0)


def test_vars_length_matches_size():
    model = SumModel(*make_models())
    # three models given
    assert len(model.vars) == model.size == 3


def test_vars_sum_equals_total_variance():
    model = SumModel(*make_models())
    # 2.0 + 0.5 + 1.5 = 4.0
    assert sum(model.vars) == pytest.approx(4.0)
    assert model.var == pytest.approx(4.0)


def test_vars_matches_sub_model_var():
    model = SumModel(*make_models())
    # each entry is the variance of the corresponding contained model
    np.testing.assert_allclose(model.vars, [sub.var for sub in model.models])


def test_vars_excludes_sum_nugget():
    model = SumModel(*make_models(), nugget=10.0)
    # nugget belongs to the sum model, variances stay 2.0, 0.5, 1.5
    np.testing.assert_allclose(model.vars, [2.0, 0.5, 1.5])


def test_vars_excludes_sub_model_nuggets():
    model = SumModel(
        Gaussian(var=2.0, nugget=0.7), Exponential(var=3.0, nugget=0.9)
    )
    # sub nuggets are set to zero and not added to the variances
    np.testing.assert_allclose(model.vars, [2.0, 3.0])


def test_vars_keyword_resets_variances():
    model = SumModel(*make_models(), vars=[1.0, 2.0, 3.0])
    # given vars replace (2.0, 0.5, 1.5)
    np.testing.assert_allclose(model.vars, [1.0, 2.0, 3.0])
    # 1.0 + 2.0 + 3.0 = 6.0
    assert model.var == pytest.approx(6.0)


def test_vars_keyword_with_model_classes():
    model = SumModel(Gaussian, Exponential, vars=[0.25, 0.75])
    # given vars are used directly
    np.testing.assert_allclose(model.vars, [0.25, 0.75])


def test_vars_scaled_evenly_by_var_keyword():
    model = SumModel(*make_models(), var=8.0)
    # factor 8.0 / 4.0 = 2: (2.0*2, 0.5*2, 1.5*2) = (4.0, 1.0, 3.0)
    np.testing.assert_allclose(model.vars, [4.0, 1.0, 3.0])


def test_vars_scaled_evenly_when_total_var_reset():
    model = SumModel(*make_models())
    model.var = 2.0
    # factor 2.0 / 4.0 = 0.5: (2.0*0.5, 0.5*0.5, 1.5*0.5) = (1.0, 0.25, 0.75)
    np.testing.assert_allclose(model.vars, [1.0, 0.25, 0.75])


def test_vars_unchanged_by_len_scale_reset():
    model = SumModel(*make_models())
    model.len_scale = 20.0
    # resetting the length scale only scales length scales
    np.testing.assert_allclose(model.vars, [2.0, 0.5, 1.5])


def test_vars_unchanged_by_len_scales_keyword():
    model = SumModel(*make_models(), len_scales=[1.0, 2.0, 3.0])
    # len_scales does not touch the variances
    np.testing.assert_allclose(model.vars, [2.0, 0.5, 1.5])


# LOOKS WRONG: "should preferably be set by ``vars`` and ``length_scales``" (also "length_scale_<i>"), I would expect ``len_scales`` and "len_scale_<i>", because the documented parameter and property are ``len_scales``.
# LOOKS WRONG: "length scale of the sum model is the variance-weighted sum of the length scales", I would expect "variance-ratio-weighted sum" (weights var_i / var), because weighting by raw variances would make the length scale grow with the total variance.
# NOT SETTLED: When ``vars`` and ``var`` are both passed, should ``var`` rescale the given ``vars``, should ``vars`` override ``var``, or should this be rejected?
