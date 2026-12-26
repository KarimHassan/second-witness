import gstools as gs
import numpy as np
import pytest

from gstools.covmodel.sum_tools import sum_set_len_weights


def make_model(variances=(1.0, 1.0, 1.0), lengths=(2.0, 5.0, 9.0)):
    return (
        gs.Gaussian(dim=2, var=variances[0], len_scale=lengths[0])
        + gs.Exponential(dim=2, var=variances[1], len_scale=lengths[1])
        + gs.Spherical(dim=2, var=variances[2], len_scale=lengths[2])
    )


def get_lengths(model):
    return np.array([model[i].len_scale for i in range(3)], dtype=float)


def test_desired_len_scale_is_reached():
    model = make_model(variances=(1.0, 2.0, 3.0))
    sum_set_len_weights(model, [1.0, 2.0, 3.0], len_scale=12.0)
    # requested total length scale = 12
    assert model.len_scale == pytest.approx(12.0)


def test_current_len_scale_is_kept_by_default():
    model = make_model(variances=(1.0, 2.0, 3.0))
    before = model.len_scale
    sum_set_len_weights(model, [3.0, 2.0, 1.0])
    # no len_scale given, so total = value before the call
    assert model.len_scale == pytest.approx(before)


def test_equal_weights_and_variances_give_equal_lengths():
    model = make_model()
    sum_set_len_weights(model, [1.0, 1.0, 1.0], len_scale=10.0)
    lengths = get_lengths(model)
    # identical weights and variances: l1 / l0 = 1, l2 / l0 = 1
    np.testing.assert_allclose(lengths / lengths[0], [1.0, 1.0, 1.0])
    assert model.len_scale == pytest.approx(10.0)


def test_lengths_follow_weights_for_equal_variances():
    model = make_model()
    sum_set_len_weights(model, [1.0, 2.0, 5.0], len_scale=8.0)
    lengths = get_lengths(model)
    # relative to first weight: 1/1 = 1, 2/1 = 2, 5/1 = 5
    np.testing.assert_allclose(lengths / lengths[0], [1.0, 2.0, 5.0])
    assert model.len_scale == pytest.approx(8.0)


def test_common_factor_in_weights_has_no_effect():
    first = make_model(variances=(1.0, 2.0, 3.0))
    second = make_model(variances=(1.0, 2.0, 3.0))
    sum_set_len_weights(first, [1.0, 2.0, 3.0], len_scale=7.0)
    # [10, 20, 30] = 10 * [1, 2, 3], the same relative weights
    sum_set_len_weights(second, [10.0, 20.0, 30.0], len_scale=7.0)
    np.testing.assert_allclose(get_lengths(first), get_lengths(second))


@pytest.mark.parametrize("skipped", [0, 1, 2])
def test_skipped_model_is_unchanged(skipped):
    model = make_model(lengths=(2.0, 3.0, 4.0))
    before = get_lengths(model)
    sum_set_len_weights(model, [1.0, 3.0], skip=[skipped], len_scale=20.0)
    after = get_lengths(model)
    assert after[skipped] == pytest.approx(before[skipped])
    others = [i for i in range(3) if i != skipped]
    # equal variances, weights 1 and 3: second / first = 3 / 1 = 3
    assert after[others[1]] / after[others[0]] == pytest.approx(3.0)
    assert model.len_scale == pytest.approx(20.0)


def test_skip_with_default_len_scale_keeps_total():
    model = make_model()
    before = model.len_scale
    first_length = model[0].len_scale
    sum_set_len_weights(model, [1.0, 1.0], skip=[0])
    assert model[0].len_scale == pytest.approx(first_length)
    # equal weights and variances: l2 / l1 = 1 / 1 = 1
    assert model[2].len_scale / model[1].len_scale == pytest.approx(1.0)
    assert model.len_scale == pytest.approx(before)


@pytest.mark.parametrize("weights", [[1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
def test_wrong_number_of_weights_raises(weights):
    model = make_model()
    # required number = 3 models - 0 skipped = 3
    with pytest.raises(ValueError):
        sum_set_len_weights(model, weights)


def test_weight_count_must_account_for_skip():
    model = make_model()
    # required number = 3 models - 1 skipped = 2, but 3 are given
    with pytest.raises(ValueError):
        sum_set_len_weights(model, [1.0, 1.0, 1.0], skip=[1])


# NOT SETTLED: with unequal component variances, do the weights set the ratios of the length scales themselves or of their variance-weighted contributions, and how is the total len_scale calculated from the components?
