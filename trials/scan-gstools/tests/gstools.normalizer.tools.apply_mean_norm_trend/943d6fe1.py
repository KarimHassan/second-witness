import numpy as np
import pytest

from gstools.normalizer import LogNormal
from gstools.normalizer.tools import apply_mean_norm_trend


def _pos_1d():
    return (np.array([0.0, 1.0, 2.0]),)


def _pos_2d():
    return (np.array([0.0, 1.0, 2.0]), np.array([10.0, 20.0, 30.0]))


def _field():
    return np.array([-1.0, 0.0, 2.0])


def test_defaults_leave_field_unchanged():
    result = apply_mean_norm_trend(_pos_1d(), _field())
    # no mean, normalizer or trend: [-1, 0, 2]
    np.testing.assert_allclose(result, [-1.0, 0.0, 2.0])


def test_constant_mean_is_added():
    result = apply_mean_norm_trend(_pos_1d(), _field(), mean=5.0)
    # [-1+5, 0+5, 2+5] = [4, 5, 7]
    np.testing.assert_allclose(result, [4.0, 5.0, 7.0])


def test_constant_trend_without_normalizer_behaves_like_mean():
    result = apply_mean_norm_trend(_pos_1d(), _field(), trend=5.0)
    # [-1+5, 0+5, 2+5] = [4, 5, 7]
    np.testing.assert_allclose(result, [4.0, 5.0, 7.0])


def test_mean_and_trend_without_normalizer_both_added():
    result = apply_mean_norm_trend(_pos_1d(), _field(), mean=2.0, trend=10.0)
    # [-1+2+10, 0+2+10, 2+2+10] = [11, 12, 14]
    np.testing.assert_allclose(result, [11.0, 12.0, 14.0])


def test_integer_field_with_fractional_mean():
    field = np.array([1, 2, 3])
    result = apply_mean_norm_trend(_pos_1d(), field, mean=0.5)
    # [1+0.5, 2+0.5, 3+0.5] = [1.5, 2.5, 3.5]
    np.testing.assert_allclose(result, [1.5, 2.5, 3.5])


def test_callable_mean_uses_positions_1d():
    result = apply_mean_norm_trend(_pos_1d(), _field(), mean=lambda x: 3 * x)
    # [-1+0, 0+3, 2+6] = [-1, 3, 8]
    np.testing.assert_allclose(result, [-1.0, 3.0, 8.0])


def test_callable_trend_uses_positions_2d():
    result = apply_mean_norm_trend(
        _pos_2d(), _field(), trend=lambda x, y: x + 2 * y
    )
    # trend = [0+20, 1+40, 2+60] = [20, 41, 62]
    # field + trend = [19, 41, 64]
    np.testing.assert_allclose(result, [19.0, 41.0, 64.0])


def test_normalizer_denormalizes_field():
    result = apply_mean_norm_trend(
        _pos_1d(), _field(), normalizer=LogNormal()
    )
    # log-normal de-normalization is exp: [e^-1, e^0, e^2]
    np.testing.assert_allclose(result, np.exp([-1.0, 0.0, 2.0]))


def test_mean_is_applied_before_denormalization():
    result = apply_mean_norm_trend(
        _pos_1d(), _field(), mean=1.0, normalizer=LogNormal()
    )
    # exp([-1+1, 0+1, 2+1]) = [e^0, e^1, e^3]
    np.testing.assert_allclose(result, np.exp([0.0, 1.0, 3.0]))


def test_trend_is_applied_after_denormalization():
    result = apply_mean_norm_trend(
        _pos_1d(), _field(), normalizer=LogNormal(), trend=10.0
    )
    # [e^-1+10, e^0+10, e^2+10]
    expected = np.exp([-1.0, 0.0, 2.0]) + 10.0
    np.testing.assert_allclose(result, expected)


def test_callable_mean_normalizer_and_callable_trend_combined():
    result = apply_mean_norm_trend(
        _pos_1d(),
        _field(),
        mean=lambda x: x,
        normalizer=LogNormal(),
        trend=lambda x: 100 * x,
    )
    # field + mean = [-1+0, 0+1, 2+2] = [-1, 1, 4]
    # exp, then + [0, 100, 200]
    expected = [np.exp(-1.0), np.exp(1.0) + 100.0, np.exp(4.0) + 200.0]
    np.testing.assert_allclose(result, expected)


def test_structured_mesh_with_callables():
    pos = (np.array([0.0, 1.0]), np.array([0.0, 10.0, 20.0]))
    field = np.ones((2, 3))
    result = apply_mean_norm_trend(
        pos,
        field,
        mean=lambda x, y: x,
        trend=lambda x, y: y,
        mesh_type="structured",
    )
    # value[i, j] = 1 + x[i] + y[j]
    # x=0: [1+0+0, 1+0+10, 1+0+20] = [1, 11, 21]
    # x=1: [1+1+0, 1+1+10, 1+1+20] = [2, 12, 22]
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, [[1.0, 11.0, 21.0], [2.0, 12.0, 22.0]])


def test_vector_field_with_constant_mean():
    field = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result = apply_mean_norm_trend(
        _pos_2d(), field, mean=1.0, value_type="vector"
    )
    # every component + 1: [[2, 3, 4], [5, 6, 7]]
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])


def test_stacked_fields_are_each_transformed():
    fields = [np.array([-1.0, 0.0, 2.0]), np.array([1.0, 1.0, 1.0])]
    result = apply_mean_norm_trend(
        _pos_1d(),
        fields,
        mean=1.0,
        normalizer=LogNormal(),
        trend=2.0,
        stacked=True,
    )
    # field 0: exp([0, 1, 3]) + 2
    # field 1: exp([2, 2, 2]) + 2
    assert len(result) == 2
    np.testing.assert_allclose(result[0], np.exp([0.0, 1.0, 3.0]) + 2.0)
    np.testing.assert_allclose(result[1], np.exp([2.0, 2.0, 2.0]) + 2.0)


def test_check_shape_false_gives_same_values_for_valid_input():
    result = apply_mean_norm_trend(
        _pos_1d(), _field(), mean=5.0, check_shape=False
    )
    # [-1+5, 0+5, 2+5] = [4, 5, 7]
    np.testing.assert_allclose(result, [4.0, 5.0, 7.0])


# NOT SETTLED: in-place behaviour is not stated; may the function modify the caller's field array (or arrays in a stacked list), or must it always work on a copy?
# NOT SETTLED: for value_type="vector", should a callable mean or trend return one value per point (shared by all components) or one per component and point?
