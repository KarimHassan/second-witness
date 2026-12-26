import numpy as np
import pytest

from gstools import Exponential, Gaussian, Matern
from gstools.covmodel.base import SumModel


def make_model(nugget=0.0):
    # variances 1, 2, 3 (total 6); length scales 1, 5, 10
    return SumModel(
        Gaussian(dim=2, var=1.0, len_scale=1.0),
        Exponential(dim=2, var=2.0, len_scale=5.0),
        Matern(dim=2, var=3.0, len_scale=10.0),
        nugget=nugget,
    )


def assert_vars(model, expected):
    np.testing.assert_allclose(model.vars, expected, rtol=1e-10)
    # the variance of the sum model is the sum of the sub variances
    np.testing.assert_allclose(model.var, np.sum(expected), rtol=1e-10)


def test_weights_split_current_variance():
    model = make_model()
    model.set_var_weights([1, 1, 2])
    # total 6; 6*1/4 = 1.5, 6*1/4 = 1.5, 6*2/4 = 3
    assert_vars(model, [1.5, 1.5, 3.0])


def test_weights_with_new_total_variance():
    model = make_model()
    model.set_var_weights([1, 2, 5], var=16.0)
    # 16*1/8 = 2, 16*2/8 = 4, 16*5/8 = 10
    assert_vars(model, [2.0, 4.0, 10.0])


@pytest.mark.parametrize("factor", [0.01, 1.0, 250.0])
def test_weights_act_as_ratios(factor):
    model = make_model()
    model.set_var_weights(factor * np.array([3.0, 2.0, 1.0]))
    # total 6; 6*3/6 = 3, 6*2/6 = 2, 6*1/6 = 1
    assert_vars(model, [3.0, 2.0, 1.0])


def test_tuple_weights():
    model = make_model()
    model.set_var_weights((2, 3, 5), var=20.0)
    # 20*0.2 = 4, 20*0.3 = 6, 20*0.5 = 10
    assert_vars(model, [4.0, 6.0, 10.0])


@pytest.mark.parametrize(
    "skip, expected",
    [
        # keep var_0 = 1; remaining 6-1 = 5 split 1:4 -> 1, 4
        ([0], [1.0, 1.0, 4.0]),
        # keep var_1 = 2; remaining 6-2 = 4 split 1:4 -> 0.8, 3.2
        ([1], [0.8, 2.0, 3.2]),
        # keep var_2 = 3; remaining 6-3 = 3 split 1:4 -> 0.6, 2.4
        ([2], [0.6, 2.4, 3.0]),
    ],
)
def test_skip_one_model_keeps_total(skip, expected):
    model = make_model()
    model.set_var_weights([1, 4], skip=skip)
    assert_vars(model, expected)


def test_skip_with_new_total_variance():
    model = make_model()
    model.set_var_weights([1, 3], skip=[1], var=10.0)
    # keep var_1 = 2; remaining 10-2 = 8 split 1:3 -> 2, 6
    assert_vars(model, [2.0, 2.0, 6.0])


def test_skip_two_models():
    model = make_model()
    model.set_var_weights([7], skip=[0, 2], var=9.0)
    # keep 1 and 3; remaining 9-1-3 = 5 goes to model 1
    assert_vars(model, [1.0, 5.0, 3.0])


def test_length_scales_and_nugget_unchanged():
    model = make_model(nugget=0.5)
    model.set_var_weights([1, 1, 2], var=8.0)
    # 8/4 = 2, 8/4 = 2, 8*2/4 = 4
    assert_vars(model, [2.0, 2.0, 4.0])
    np.testing.assert_allclose(model.len_scales, [1.0, 5.0, 10.0])
    assert model.nugget == pytest.approx(0.5)
    # sill = var + nugget = 8 + 0.5
    assert model.sill == pytest.approx(8.5)


def test_ratios_and_total_length_scale_follow_new_variances():
    model = make_model()
    model.set_var_weights([1, 1, 2])
    # ratios 1/4, 1/4, 2/4
    np.testing.assert_allclose(model.ratios, [0.25, 0.25, 0.5])
    # 0.25*1 + 0.25*5 + 0.5*10 = 6.5
    assert model.len_scale == pytest.approx(6.5)


def test_sub_models_receive_new_variances():
    model = make_model()
    model.set_var_weights([1, 1, 2])
    # same split as above: 1.5, 1.5, 3
    np.testing.assert_allclose([m.var for m in model.models], [1.5, 1.5, 3.0])


@pytest.mark.parametrize("weights", [[1, 1], [1, 1, 1, 1]])
def test_wrong_number_of_weights_raises(weights):
    model = make_model()
    with pytest.raises(ValueError):
        model.set_var_weights(weights)


@pytest.mark.parametrize("weights", [[1], [1, 1, 1]])
def test_wrong_number_of_weights_with_skip_raises(weights):
    model = make_model()
    # 3 models - 1 skipped = 2 weights required
    with pytest.raises(ValueError):
        model.set_var_weights(weights, skip=[0])


# LOOKS WRONG: the length scale is called the "variance-weighted sum" of the sub length scales, I would expect the variance-ratio-weighted sum (a weighted mean), because weighting by raw variances gives units of variance times length.
# LOOKS WRONG: the class text names `var_<i>` and `length_scale_<i>` set by `length_scales`, I would expect `len_scale_<i>` and `len_scales`, because the constructor parameter is documented as `len_scales`.
