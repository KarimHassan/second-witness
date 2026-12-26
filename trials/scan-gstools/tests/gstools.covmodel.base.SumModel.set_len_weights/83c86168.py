import numpy as np
import pytest

from gstools import Exponential, Gaussian, Matern
from gstools.covmodel.base import SumModel


def make_two(var0=1.0, var1=3.0, len0=10.0, len1=20.0, **kwargs):
    return SumModel(
        Gaussian(var=var0, len_scale=len0),
        Exponential(var=var1, len_scale=len1),
        **kwargs,
    )


def make_three(variances=(2.0, 2.0, 4.0), lengths=(10.0, 20.0, 30.0)):
    classes = (Gaussian, Exponential, Matern)
    return SumModel(
        *[
            cls(var=v, len_scale=l)
            for cls, v, l in zip(classes, variances, lengths)
        ]
    )


def test_equal_variances_keep_current_total_length_scale():
    model = make_two(var0=1.0, var1=1.0, len0=10.0, len1=30.0)
    # total = 0.5*10 + 0.5*30 = 20
    model.set_len_weights([3, 1])
    # l = c*[3, 1]; 0.5*3c + 0.5*1c = 20 -> c = 10 -> [30, 10]
    assert model.len_scales == pytest.approx([30.0, 10.0])
    assert model.len_scale == pytest.approx(20.0)


def test_equal_variances_with_new_total_length_scale():
    model = make_two(var0=1.0, var1=1.0, len0=10.0, len1=30.0)
    model.set_len_weights([1, 3], len_scale=40.0)
    # l = c*[1, 3]; 0.5*c + 0.5*3c = 40 -> c = 20 -> [20, 60]
    assert model.len_scales == pytest.approx([20.0, 60.0])
    assert model.len_scale == pytest.approx(40.0)


def test_three_equal_variances():
    model = make_three(variances=(2.0, 2.0, 2.0))
    model.set_len_weights([1, 2, 3], len_scale=12.0)
    # l = c*[1, 2, 3]; (c + 2c + 3c)/3 = 12 -> c = 6 -> [6, 12, 18]
    assert model.len_scales == pytest.approx([6.0, 12.0, 18.0])
    assert model.len_scale == pytest.approx(12.0)


def test_skip_keeps_skipped_length_scale():
    model = make_three()
    # ratios = [2, 2, 4]/8 = [0.25, 0.25, 0.5]
    # total = 0.25*10 + 0.25*20 + 0.5*30 = 22.5
    model.set_len_weights([1, 3], skip=[2])
    # remainder = 22.5 - 0.5*30 = 7.5; 0.25*c + 0.25*3c = 7.5 -> c = 7.5
    assert model.len_scales == pytest.approx([7.5, 22.5, 30.0])
    assert model.len_scale == pytest.approx(22.5)


def test_skip_middle_model_with_new_total():
    model = make_three(variances=(2.0, 4.0, 2.0))
    # ratios = [0.25, 0.5, 0.25]
    model.set_len_weights([3, 1], skip=[1], len_scale=30.0)
    # remainder = 30 - 0.5*20 = 20; 0.25*3c + 0.25*c = 20 -> c = 20
    assert model.len_scales == pytest.approx([60.0, 20.0, 20.0])
    assert model.len_scale == pytest.approx(30.0)


def test_single_free_model_takes_remainder():
    model = make_two()
    # ratios = [0.25, 0.75]
    model.set_len_weights([1], skip=[0], len_scale=30.0)
    # l1 = (30 - 0.25*10)/0.75 = 27.5/0.75 = 36.666...
    assert model.len_scales == pytest.approx([10.0, 27.5 / 0.75])
    assert model.len_scale == pytest.approx(30.0)


def test_two_skipped_models():
    model = make_three()
    model.set_len_weights([5], skip=[0, 1], len_scale=40.0)
    # l2 = (40 - 0.25*10 - 0.25*20)/0.5 = 32.5/0.5 = 65
    assert model.len_scales == pytest.approx([10.0, 20.0, 65.0])
    assert model.len_scale == pytest.approx(40.0)


@pytest.mark.parametrize("target", [None, 5.0, 50.0])
def test_unequal_variances_preserve_total_and_variances(target):
    model = make_three(variances=(1.0, 2.0, 5.0))
    # total = (1*10 + 2*20 + 5*30)/8 = 200/8 = 25
    expected = 25.0 if target is None else target
    model.set_len_weights([1, 2, 3], len_scale=target)
    assert model.len_scale == pytest.approx(expected)
    # ratios = [1, 2, 5]/8
    total = np.dot([0.125, 0.25, 0.625], model.len_scales)
    assert total == pytest.approx(expected)
    assert model.vars == pytest.approx([1.0, 2.0, 5.0])
    assert model.var == pytest.approx(8.0)  # 1 + 2 + 5


def test_weights_are_relative():
    first = make_three(variances=(1.0, 2.0, 5.0))
    second = make_three(variances=(1.0, 2.0, 5.0))
    first.set_len_weights([1, 2, 3])
    second.set_len_weights([10, 20, 30])
    assert first.len_scales == pytest.approx(second.len_scales)


def test_sub_models_and_variogram_are_updated():
    model = make_two(var0=2.0, var1=2.0, nugget=0.5)
    model.set_len_weights([1, 2], len_scale=15.0)
    # 0.5*c + 0.5*2c = 15 -> c = 10 -> [10, 20]
    assert model.models[0].len_scale == pytest.approx(10.0)
    assert model.models[1].len_scale == pytest.approx(20.0)
    assert model.nugget == pytest.approx(0.5)
    r = np.array([1.0, 5.0, 25.0])
    # sum of sub-variograms plus the nugget
    expected = (
        Gaussian(var=2.0, len_scale=10.0).variogram(r)
        + Exponential(var=2.0, len_scale=20.0).variogram(r)
        + 0.5
    )
    np.testing.assert_allclose(model.variogram(r), expected)


@pytest.mark.parametrize("weights", [[1], [1, 2, 3]])
def test_wrong_number_of_weights_raises(weights):
    model = make_two()
    with pytest.raises(ValueError):
        model.set_len_weights(weights)


def test_wrong_number_of_weights_with_skip_raises():
    model = make_three()
    with pytest.raises(ValueError):
        model.set_len_weights([1, 2, 3], skip=[0])


# LOOKS WRONG: the class says the sum length scale is the "variance-weighted sum" of sub length scales, I would expect "variance-ratio-weighted sum" (weighted mean), because weighting by raw variances gives units of variance times length.
# LOOKS WRONG: the **opt_arg text names `length_scale_<i>` and `length_scales`, I would expect `len_scale_<i>` and `len_scales`, because the listed parameter is `len_scales`.
# LOOKS WRONG: `anis` is said to be ignored if multiple `len_scales` are given, I would expect multiple values of `len_scale`, because `len_scales` holds one length per sub-model rather than one per direction.
# NOT SETTLED: with unequal variances, are the new sub length scales proportional to the weights, or are the variance-ratio-times-length contributions to the total proportional to them?
