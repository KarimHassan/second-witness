import numpy as np
import pytest

from gstools import Exponential, Gaussian
from gstools.covmodel.base import SumModel

R = np.array([0.0, 1.0, 4.0, 10.0])
RTOL = 1e-12


def make_sum(**kwargs):
    # rescale=1 gives exp(-r/l) for Exponential and exp(-(r/l)^2) for Gaussian
    m1 = Exponential(dim=3, var=1.0, len_scale=2.0, rescale=1.0)
    m2 = Gaussian(dim=3, var=3.0, len_scale=6.0, rescale=1.0)
    return SumModel(m1, m2, **kwargs)


def expected_cor(r, w1, l1, w2, l2):
    return w1 * np.exp(-r / l1) + w2 * np.exp(-((r / l2) ** 2))


def test_correlation_is_variance_weighted_sum():
    # var = 1 + 3 = 4, weights 1/4 = 0.25 and 3/4 = 0.75
    # cor(r) = 0.25*exp(-r/2) + 0.75*exp(-(r/6)^2)
    expected = expected_cor(R, 0.25, 2.0, 0.75, 6.0)
    np.testing.assert_allclose(make_sum().correlation(R), expected, rtol=RTOL)


def test_correlation_at_zero_is_one():
    # 0.25*1 + 0.75*1 = 1
    np.testing.assert_allclose(make_sum().correlation(0.0), 1.0, rtol=RTOL)


def test_correlation_scalar_input():
    # 0.25*exp(-3/2) + 0.75*exp(-(3/6)^2)
    expected = 0.25 * np.exp(-1.5) + 0.75 * np.exp(-0.25)
    np.testing.assert_allclose(make_sum().correlation(3.0), expected, rtol=RTOL)


def test_correlation_preserves_array_shape():
    r = np.array([[0.5, 1.0, 2.0], [3.0, 4.0, 5.0]])
    result = make_sum().correlation(r)
    assert np.shape(result) == (2, 3)
    # same weighted formula, elementwise
    np.testing.assert_allclose(
        result, expected_cor(r, 0.25, 2.0, 0.75, 6.0), rtol=RTOL
    )


def test_correlation_with_default_rescale_matches_weighted_submodels():
    m1 = Exponential(dim=2, var=2.0, len_scale=3.0)
    m2 = Gaussian(dim=2, var=0.5, len_scale=7.0)
    model = SumModel(m1, m2)
    # weights 2/2.5 = 0.8 and 0.5/2.5 = 0.2
    expected = 0.8 * m1.correlation(R) + 0.2 * m2.correlation(R)
    np.testing.assert_allclose(model.correlation(R), expected, rtol=RTOL)


def test_correlation_single_model():
    model = SumModel(Exponential(var=5.0, len_scale=2.0, rescale=1.0))
    # weight 5/5 = 1, so cor(r) = exp(-r/2)
    np.testing.assert_allclose(model.correlation(R), np.exp(-R / 2), rtol=RTOL)


def test_correlation_ignores_nugget():
    model = make_sum(nugget=2.0)
    # nugget is not part of the correlation function: weights stay 0.25, 0.75
    expected = expected_cor(R, 0.25, 2.0, 0.75, 6.0)
    np.testing.assert_allclose(model.correlation(R), expected, rtol=RTOL)


def test_correlation_with_vars_argument():
    model = make_sum(vars=[3.0, 1.0])
    # var = 3 + 1 = 4, weights 0.75 and 0.25
    expected = expected_cor(R, 0.75, 2.0, 0.25, 6.0)
    np.testing.assert_allclose(model.correlation(R), expected, rtol=RTOL)


def test_correlation_with_len_scales_argument():
    model = make_sum(len_scales=[5.0, 8.0])
    # weights stay 0.25, 0.75; lengths are now 5 and 8
    expected = expected_cor(R, 0.25, 5.0, 0.75, 8.0)
    np.testing.assert_allclose(model.correlation(R), expected, rtol=RTOL)


def test_correlation_unchanged_by_total_variance_reset():
    model = make_sum()
    model.var = 8.0
    # vars scale by 8/4 = 2 to 2 and 6; weights 2/8 = 0.25, 6/8 = 0.75
    expected = expected_cor(R, 0.25, 2.0, 0.75, 6.0)
    np.testing.assert_allclose(model.correlation(R), expected, rtol=RTOL)


def test_correlation_after_total_len_scale_reset():
    model = make_sum()
    model.len_scale = 10.0
    # old len_scale = 0.25*2 + 0.75*6 = 5, factor 10/5 = 2, lengths 4 and 12
    expected = expected_cor(R, 0.25, 4.0, 0.75, 12.0)
    np.testing.assert_allclose(model.correlation(R), expected, rtol=RTOL)


def test_correlation_follows_updated_vars():
    model = make_sum()
    model.correlation(R)
    model.vars = [2.0, 2.0]
    # weights 2/4 = 0.5 each
    expected = expected_cor(R, 0.5, 2.0, 0.5, 6.0)
    np.testing.assert_allclose(model.correlation(R), expected, rtol=RTOL)


@pytest.mark.parametrize("r", [0.1, 1.0, 100.0])
def test_correlation_of_empty_sum_is_zero_at_positive_distance(r):
    # pure nugget model: no spatial correlation between distinct points
    model = SumModel(nugget=1.5)
    np.testing.assert_allclose(model.correlation(r), 0.0, atol=1e-15)


# LOOKS WRONG: `vars` and ``length_scales`` / ``length_scale_<i>`` are named as the way to set sub-model values, I would expect ``len_scales`` / ``len_scale_<i>``, because the constructor parameter is `len_scales`.
# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", because `nugget_bounds` already covers the nugget.
