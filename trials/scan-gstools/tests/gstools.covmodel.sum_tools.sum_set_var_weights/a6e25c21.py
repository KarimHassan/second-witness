import numpy as np
import pytest

import gstools as gs
from gstools.covmodel.sum_tools import sum_set_var_weights


def make_model():
    # sub-variances 1, 2, 5; total = 1 + 2 + 5 = 8
    return gs.SumModel(
        gs.Gaussian(dim=2, var=1.0, len_scale=2.0),
        gs.Exponential(dim=2, var=2.0, len_scale=3.0),
        gs.Spherical(dim=2, var=5.0, len_scale=4.0),
    )


def sub_vars(model):
    return [m.var for m in model.models]


def test_normalized_weights_with_given_var():
    model = make_model()
    sum_set_var_weights(model, [0.2, 0.3, 0.5], var=10.0)
    # 0.2*10 = 2, 0.3*10 = 3, 0.5*10 = 5
    np.testing.assert_allclose(sub_vars(model), [2.0, 3.0, 5.0])
    # 2 + 3 + 5 = 10
    assert model.var == pytest.approx(10.0)


def test_default_var_keeps_current_variance():
    model = make_model()
    sum_set_var_weights(model, [0.5, 0.25, 0.25])
    # 0.5*8 = 4, 0.25*8 = 2, 0.25*8 = 2
    np.testing.assert_allclose(sub_vars(model), [4.0, 2.0, 2.0])
    # 4 + 2 + 2 = 8
    assert model.var == pytest.approx(8.0)


def test_weights_are_relative_to_their_sum():
    model = make_model()
    sum_set_var_weights(model, [1, 1, 2], var=12.0)
    # sum of weights = 4; 1/4*12 = 3, 1/4*12 = 3, 2/4*12 = 6
    np.testing.assert_allclose(sub_vars(model), [3.0, 3.0, 6.0])
    # 3 + 3 + 6 = 12
    assert model.var == pytest.approx(12.0)


@pytest.mark.parametrize("weights", [(0.2, 0.3, 0.5), np.array([0.2, 0.3, 0.5])])
def test_weights_accepts_other_iterables(weights):
    model = make_model()
    sum_set_var_weights(model, weights, var=20.0)
    # 0.2*20 = 4, 0.3*20 = 6, 0.5*20 = 10
    np.testing.assert_allclose(sub_vars(model), [4.0, 6.0, 10.0])


def test_skip_keeps_skipped_variance_and_reaches_given_var():
    model = make_model()
    sum_set_var_weights(model, [0.25, 0.75], skip=[1], var=10.0)
    # remaining = 10 - 2 = 8; 0.25*8 = 2, skipped = 2, 0.75*8 = 6
    np.testing.assert_allclose(sub_vars(model), [2.0, 2.0, 6.0])
    # 2 + 2 + 6 = 10
    assert model.var == pytest.approx(10.0)


def test_skip_with_default_var():
    model = make_model()
    sum_set_var_weights(model, [0.5, 0.5], skip=[0])
    # remaining = 8 - 1 = 7; skipped = 1, 0.5*7 = 3.5, 0.5*7 = 3.5
    np.testing.assert_allclose(sub_vars(model), [1.0, 3.5, 3.5])
    # 1 + 3.5 + 3.5 = 8
    assert model.var == pytest.approx(8.0)


def test_skip_multiple_models():
    model = make_model()
    sum_set_var_weights(model, [1.0], skip=(0, 2), var=9.0)
    # remaining = 9 - 1 - 5 = 3, all assigned to model 1
    np.testing.assert_allclose(sub_vars(model), [1.0, 3.0, 5.0])
    # 1 + 3 + 5 = 9
    assert model.var == pytest.approx(9.0)


def test_length_scales_are_unchanged():
    model = make_model()
    sum_set_var_weights(model, [0.2, 0.3, 0.5], var=10.0)
    # only variances are set, so length scales stay 2, 3, 4
    np.testing.assert_allclose([m.len_scale for m in model.models], [2, 3, 4])


@pytest.mark.parametrize("weights", [[0.5, 0.5], [0.25, 0.25, 0.25, 0.25]])
def test_wrong_number_of_weights_raises(weights):
    model = make_model()
    # 3 models and no skip require exactly 3 weights
    with pytest.raises(ValueError):
        sum_set_var_weights(model, weights)


def test_wrong_number_of_weights_with_skip_raises():
    model = make_model()
    # 3 models - 1 skipped = 2 weights required, 3 given
    with pytest.raises(ValueError):
        sum_set_var_weights(model, [0.2, 0.3, 0.5], skip=[1])
