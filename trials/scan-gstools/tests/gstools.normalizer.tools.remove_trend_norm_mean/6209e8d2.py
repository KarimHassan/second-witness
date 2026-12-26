import numpy as np
import pytest

from gstools.normalizer import BoxCox, LogNormal
from gstools.normalizer.tools import remove_trend_norm_mean


def _pos():
    return (np.array([0.0, 1.0, 2.0]), np.array([1.0, 0.0, 3.0]))


def _trend(x, y):
    return x + 2.0 * y


def _mean(x, y):
    return x * y


def test_defaults_leave_field_unchanged():
    field = np.array([1.5, -2.0, 4.0])
    result = remove_trend_norm_mean(_pos(), field)
    # nothing to remove: [1.5, -2, 4]
    np.testing.assert_allclose(result, [1.5, -2.0, 4.0])


def test_constant_mean_is_subtracted():
    result = remove_trend_norm_mean(_pos(), np.array([5.0, 6.0, 7.0]), mean=2.0)
    # [5-2, 6-2, 7-2] = [3, 4, 5]
    np.testing.assert_allclose(result, [3.0, 4.0, 5.0])


def test_constant_trend_is_subtracted():
    result = remove_trend_norm_mean(_pos(), np.array([5.0, 6.0, 7.0]), trend=1.5)
    # [5-1.5, 6-1.5, 7-1.5] = [3.5, 4.5, 5.5]
    np.testing.assert_allclose(result, [3.5, 4.5, 5.5])


def test_list_field_is_accepted():
    result = remove_trend_norm_mean(_pos(), [5.0, 6.0, 7.0], mean=1.0)
    # [5-1, 6-1, 7-1] = [4, 5, 6]
    np.testing.assert_allclose(result, [4.0, 5.0, 6.0])


def test_callable_mean_and_trend_unstructured():
    field = np.array([10.0, 20.0, 30.0])
    result = remove_trend_norm_mean(_pos(), field, mean=_mean, trend=_trend)
    # trend = x+2y = [2, 1, 8]; mean = x*y = [0, 0, 6]
    # [10-2-0, 20-1-0, 30-8-6] = [8, 19, 16]
    np.testing.assert_allclose(result, [8.0, 19.0, 16.0])


def test_order_is_trend_then_normalize_then_mean():
    # field - 2 = [1, e, e^2]
    field = 2.0 + np.exp([0.0, 1.0, 2.0])
    result = remove_trend_norm_mean(
        _pos(), field, mean=0.5, normalizer=LogNormal(), trend=2.0
    )
    # log([1, e, e^2]) - 0.5 = [-0.5, 0.5, 1.5]
    np.testing.assert_allclose(result, [-0.5, 0.5, 1.5])


def test_boxcox_with_given_parameter():
    field = np.array([3.0, 4.0, 6.0])
    result = remove_trend_norm_mean(
        _pos(), field, mean=1.0, normalizer=BoxCox(lmbda=2.0), trend=1.0
    )
    # y = field-1 = [2, 3, 5]; (y^2-1)/2 = [1.5, 4, 12]; minus 1 = [0.5, 3, 11]
    np.testing.assert_allclose(result, [0.5, 3.0, 11.0])


def test_structured_mesh_with_callable_trend():
    pos = (np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    field = np.array([[100.0, 101.0, 102.0], [103.0, 104.0, 105.0]])
    result = remove_trend_norm_mean(
        pos,
        field,
        mean=1.0,
        trend=lambda x, y: 10.0 * x + y,
        mesh_type="structured",
    )
    # trend = [[0, 1, 2], [10, 11, 12]]
    # field - trend = [[100, 100, 100], [93, 93, 93]]; minus 1
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, [[99.0, 99.0, 99.0], [92.0, 92.0, 92.0]])


def test_vector_field_unstructured():
    field = np.array([[5.0, 6.0, 7.0], [10.0, 20.0, 30.0]])
    result = remove_trend_norm_mean(
        _pos(), field, mean=2.0, trend=1.0, value_type="vector"
    )
    # every entry minus 1 minus 2
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, [[2.0, 3.0, 4.0], [7.0, 17.0, 27.0]])


def test_vector_field_structured():
    pos = (np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    field = np.arange(12.0).reshape(2, 2, 3)
    result = remove_trend_norm_mean(
        pos, field, mean=2.0, mesh_type="structured", value_type="vector"
    )
    # arange(12) - 2 = -2 ... 9
    assert result.shape == (2, 2, 3)
    np.testing.assert_allclose(result, np.arange(-2.0, 10.0).reshape(2, 2, 3))


def test_stacked_fields():
    fields = [np.array([5.0, 6.0, 7.0]), np.array([10.0, 20.0, 30.0])]
    result = remove_trend_norm_mean(
        _pos(), fields, mean=2.0, trend=1.0, stacked=True
    )
    # every entry minus 1 minus 2
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, [[2.0, 3.0, 4.0], [7.0, 17.0, 27.0]])


def test_stacked_fields_use_same_callables_and_normalizer():
    # trend = x+2y = [2, 1, 8]
    trend = np.array([2.0, 1.0, 8.0])
    fields = [
        trend + np.exp([0.0, 1.0, 2.0]),
        trend + np.exp([3.0, 4.0, 5.0]),
    ]
    result = remove_trend_norm_mean(
        _pos(),
        fields,
        mean=_mean,
        normalizer=LogNormal(),
        trend=_trend,
        stacked=True,
    )
    # mean = x*y = [0, 0, 6]
    # [0, 1, 2-6] = [0, 1, -4]; [3, 4, 5-6] = [3, 4, -1]
    np.testing.assert_allclose(
        result, [[0.0, 1.0, -4.0], [3.0, 4.0, -1.0]], atol=1e-12
    )


def test_check_shape_false_with_preformatted_input():
    pos = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0]])
    field = np.array([5.0, 6.0, 7.0])
    result = remove_trend_norm_mean(
        pos, field, mean=2.0, trend=1.0, check_shape=False
    )
    # [5-1-2, 6-1-2, 7-1-2] = [2, 3, 4]
    np.testing.assert_allclose(result, [2.0, 3.0, 4.0])


def test_wrong_field_size_is_rejected_when_checking_shape():
    with pytest.raises(ValueError):
        remove_trend_norm_mean(_pos(), np.array([1.0, 2.0]), check_shape=True)


def test_fit_normalizer_returns_field_and_normalizer():
    x = np.linspace(0.0, 1.0, 20)
    detrended = np.exp(np.linspace(-1.0, 2.0, 20))
    field = detrended + 5.0 * x
    result = remove_trend_norm_mean(
        (x,),
        field,
        mean=0.5,
        normalizer=BoxCox(),
        trend=lambda x: 5.0 * x,
        fit_normalizer=True,
    )
    assert len(result) == 2
    out, fitted = result
    reference = BoxCox()
    reference.fit(detrended)
    # the fit uses field - trend, so it matches a direct fit on that data
    np.testing.assert_allclose(fitted.lmbda, reference.lmbda, rtol=1e-4, atol=1e-4)
    lmb = fitted.lmbda
    # Box-Cox: (y^lmb - 1)/lmb, or log(y) for lmb = 0; then subtract mean 0.5
    if np.isclose(lmb, 0.0):
        expected = np.log(detrended) - 0.5
    else:
        expected = (detrended**lmb - 1.0) / lmb - 0.5
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-8)


# NOT SETTLED: fit_normalizer and the passed object: should the normalizer instance given by the caller be fitted in place, or should a fitted copy be returned and the original left unchanged?
# NOT SETTLED: callable mean or trend with value_type="vector": should the callable return one value per point shared by all components, or one value per component?
