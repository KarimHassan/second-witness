import numpy as np
import pytest

from gstools import Exponential, Gaussian
from gstools.covmodel.base import SumModel


def make_pair(**kwargs):
    return SumModel(
        Gaussian(dim=3, var=1.0, len_scale=2.0),
        Exponential(dim=3, var=3.0, len_scale=6.0),
        **kwargs,
    )


def test_len_scale_is_variance_weighted_sum():
    model = make_pair()
    # var = 1 + 3 = 4; len_scale = 1/4 * 2 + 3/4 * 6 = 0.5 + 4.5 = 5
    assert model.len_scale == pytest.approx(5.0)


def test_len_scale_independent_of_model_order():
    model = SumModel(
        Exponential(var=3.0, len_scale=6.0),
        Gaussian(var=1.0, len_scale=2.0),
    )
    # 3/4 * 6 + 1/4 * 2 = 5
    assert model.len_scale == pytest.approx(5.0)


def test_len_scale_of_single_model():
    model = SumModel(Gaussian(var=2.5, len_scale=7.0))
    # 2.5/2.5 * 7 = 7
    assert model.len_scale == pytest.approx(7.0)


def test_len_scale_of_three_models():
    model = SumModel(
        Gaussian(var=1.0, len_scale=10.0),
        Exponential(var=2.0, len_scale=5.0),
        Gaussian(var=5.0, len_scale=4.0),
    )
    # var = 8; (1*10 + 2*5 + 5*4) / 8 = 40 / 8 = 5
    assert model.len_scale == pytest.approx(5.0)


def test_len_scale_with_equal_variances_is_mean():
    model = SumModel(
        Gaussian(var=2.0, len_scale=3.0),
        Exponential(var=2.0, len_scale=9.0),
    )
    # 0.5 * 3 + 0.5 * 9 = 6
    assert model.len_scale == pytest.approx(6.0)


def test_len_scale_not_affected_by_nugget():
    model = make_pair(nugget=10.0)
    # nugget is not part of var: 1/4 * 2 + 3/4 * 6 = 5
    assert model.len_scale == pytest.approx(5.0)


def test_len_scale_uses_reset_vars():
    model = make_pair(vars=[3.0, 1.0])
    # 3/4 * 2 + 1/4 * 6 = 1.5 + 1.5 = 3
    assert model.len_scale == pytest.approx(3.0)


def test_len_scale_uses_reset_len_scales():
    model = make_pair(len_scales=[8.0, 4.0])
    # 1/4 * 8 + 3/4 * 4 = 2 + 3 = 5
    assert model.len_scale == pytest.approx(5.0)
    assert np.allclose(model.len_scales, [8.0, 4.0])


def test_constructor_len_scale_scales_sub_models_evenly():
    model = make_pair(len_scale=10.0)
    # present total = 5; factor = 10 / 5 = 2; sub scales = [4, 12]
    assert model.len_scale == pytest.approx(10.0)
    assert np.allclose(model.len_scales, [4.0, 12.0])
    assert np.allclose(model.vars, [1.0, 3.0])


def test_constructor_len_scales_and_len_scale():
    model = make_pair(len_scales=[8.0, 4.0], len_scale=15.0)
    # present total = 1/4*8 + 3/4*4 = 5; factor = 3; sub scales = [24, 12]
    assert model.len_scale == pytest.approx(15.0)
    assert np.allclose(model.len_scales, [24.0, 12.0])


def test_setting_len_scale_scales_sub_models_evenly():
    model = make_pair()
    model.len_scale = 2.5
    # factor = 2.5 / 5 = 0.5; sub scales = [1, 3]
    assert model.len_scale == pytest.approx(2.5)
    assert np.allclose(model.len_scales, [1.0, 3.0])
    assert np.allclose(model.vars, [1.0, 3.0])
    assert model.var == pytest.approx(4.0)


def test_setting_total_var_keeps_len_scale():
    model = make_pair()
    model.var = 8.0
    # variances scaled by 2 -> [2, 6]; 2/8 * 2 + 6/8 * 6 = 5
    assert model.len_scale == pytest.approx(5.0)
    assert np.allclose(model.len_scales, [2.0, 6.0])


def test_len_scale_list_sets_main_scale_and_anisotropy():
    model = make_pair(len_scale=[10.0, 5.0, 2.5])
    # main scale = 10; anis = [5/10, 2.5/10]; factor = 10/5 = 2
    assert model.len_scale == pytest.approx(10.0)
    assert np.allclose(model.anis, [0.5, 0.25])
    assert np.allclose(model.len_scales, [4.0, 12.0])


def test_len_scale_vec_uses_total_len_scale():
    model = make_pair(anis=[0.5, 0.2])
    # len_scale = 5; vector = [5, 5*0.5, 5*0.2] = [5, 2.5, 1]
    assert model.len_scale == pytest.approx(5.0)
    assert np.allclose(model.len_scale_vec, [5.0, 2.5, 1.0])


def test_len_rescaled_equals_len_scale():
    model = make_pair()
    # rescale = 1, so len_rescaled = 5 / 1 = 5
    assert model.rescale == pytest.approx(1.0)
    assert model.len_rescaled == pytest.approx(5.0)


def test_integral_scale_is_variance_weighted_sum():
    first = Gaussian(var=1.0, len_scale=2.0)
    second = Exponential(var=3.0, len_scale=6.0)
    model = SumModel(first, second)
    # 1/4 * I_first + 3/4 * I_second
    expected = 0.25 * first.integral_scale + 0.75 * second.integral_scale
    assert model.integral_scale == pytest.approx(expected, rel=1e-5)


def test_integral_scale_argument_recalculates_len_scale():
    first = Gaussian(var=1.0, len_scale=2.0)
    second = Exponential(var=3.0, len_scale=6.0)
    present = 0.25 * first.integral_scale + 0.75 * second.integral_scale
    model = SumModel(first, second, len_scale=100.0, integral_scale=12.0)
    # len_scale=100 is ignored; integral scales are linear in len_scale,
    # so an even factor 12 / present applies to the total len_scale of 5
    assert model.integral_scale == pytest.approx(12.0, rel=1e-5)
    assert model.len_scale == pytest.approx(5.0 * 12.0 / present, rel=1e-5)


# LOOKS WRONG: the `**opt_arg` text names `length_scale_<i>` and `length_scales`, I would expect `len_scale_<i>` and `len_scales`, because the documented parameter and property are `len_scales`.
