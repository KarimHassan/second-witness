import numpy as np
import pytest

import gstools as gs
from gstools.transform.field import apply_function

X = np.array([0.0, 1.0, 2.0, 3.0])
VALUES = np.array([1.0, 2.0, 4.0, 8.0])


def make_field(values=VALUES, **kwargs):
    fld = gs.field.Field(gs.Gaussian(dim=1), **kwargs)
    fld([X], field=values.copy(), post_process=False)
    return fld


def linear_trend(x):
    return 10.0 * x


def double(data):
    return 2.0 * data


def identity(data):
    return data


def test_returns_function_of_field():
    fld = make_field()
    result = apply_function(fld, double)
    # 2 * [1, 2, 4, 8] = [2, 4, 8, 16]
    np.testing.assert_allclose(result, [2.0, 4.0, 8.0, 16.0])


def test_default_store_overwrites_field():
    fld = make_field()
    apply_function(fld, double)
    # 2 * [1, 2, 4, 8] = [2, 4, 8, 16]
    np.testing.assert_allclose(fld.field, [2.0, 4.0, 8.0, 16.0])


def test_store_false_leaves_field_unchanged():
    fld = make_field()
    result = apply_function(fld, double, store=False)
    # 2 * [1, 2, 4, 8] = [2, 4, 8, 16]
    np.testing.assert_allclose(result, [2.0, 4.0, 8.0, 16.0])
    # not stored, so still [1, 2, 4, 8]
    np.testing.assert_allclose(fld.field, [1.0, 2.0, 4.0, 8.0])


def test_store_name_saves_under_that_name():
    fld = make_field()
    result = apply_function(fld, double, store="doubled")
    # 2 * [1, 2, 4, 8] = [2, 4, 8, 16]
    np.testing.assert_allclose(result, [2.0, 4.0, 8.0, 16.0])
    np.testing.assert_allclose(fld["doubled"], [2.0, 4.0, 8.0, 16.0])
    # original stays [1, 2, 4, 8]
    np.testing.assert_allclose(fld.field, [1.0, 2.0, 4.0, 8.0])


def test_field_argument_selects_named_field():
    fld = make_field()
    fld([X], field=np.array([3.0, 5.0, 7.0, 9.0]), post_process=False, store="other")
    result = apply_function(fld, double, field="other")
    # 2 * [3, 5, 7, 9] = [6, 10, 14, 18]
    np.testing.assert_allclose(result, [6.0, 10.0, 14.0, 18.0])
    np.testing.assert_allclose(fld["other"], [6.0, 10.0, 14.0, 18.0])
    # the default field is not the one transformed
    np.testing.assert_allclose(fld.field, [1.0, 2.0, 4.0, 8.0])


def test_kwargs_are_forwarded():
    def affine(data, scale, offset):
        return scale * data + offset

    fld = make_field()
    result = apply_function(fld, affine, scale=3.0, offset=-1.0)
    # 3 * [1, 2, 4, 8] - 1 = [2, 5, 11, 23]
    np.testing.assert_allclose(result, [2.0, 5.0, 11.0, 23.0])


@pytest.mark.parametrize("function", [None, 1.0, "exp"])
def test_non_callable_raises_value_error(function):
    fld = make_field()
    with pytest.raises(ValueError):
        apply_function(fld, function)


def test_process_false_ignores_mean_normalizer_and_trend():
    fld = make_field(
        mean=5.0, normalizer=gs.normalizer.LogNormal(), trend=linear_trend
    )
    result = apply_function(fld, double, process=False)
    # raw values are used: 2 * [1, 2, 4, 8] = [2, 4, 8, 16]
    np.testing.assert_allclose(result, [2.0, 4.0, 8.0, 16.0])


def test_process_handles_trend():
    # values = trend [0, 10, 20, 30] + residual [1, 2, 4, 8]
    fld = make_field(np.array([1.0, 12.0, 24.0, 38.0]), trend=linear_trend)
    result = apply_function(fld, double, process=True)
    # [0, 10, 20, 30] + 2 * [1, 2, 4, 8] = [2, 14, 28, 46]
    np.testing.assert_allclose(result, [2.0, 14.0, 28.0, 46.0])
    np.testing.assert_allclose(fld.field, [2.0, 14.0, 28.0, 46.0])


def test_process_handles_normalizer():
    fld = make_field(normalizer=gs.normalizer.LogNormal())
    result = apply_function(fld, lambda data: data + 1.0, process=True)
    # exp(log(v) + 1) = e * v = e * [1, 2, 4, 8]
    np.testing.assert_allclose(result, np.e * np.array([1.0, 2.0, 4.0, 8.0]))


def test_process_keep_mean_identity_round_trip():
    fld = make_field(
        np.array([1.0, 12.0, 24.0, 38.0]),
        mean=0.5,
        normalizer=gs.normalizer.LogNormal(),
        trend=linear_trend,
    )
    result = apply_function(fld, identity, process=True, keep_mean=True)
    # processing in and then out with the identity returns the input
    np.testing.assert_allclose(result, [1.0, 12.0, 24.0, 38.0])


def test_process_without_keep_mean_removes_mean_before_function():
    seen = []

    def record(data):
        seen.append(np.array(data, copy=True))
        return data

    fld = make_field(mean=5.0)
    apply_function(fld, record, process=True, keep_mean=False)
    # [1, 2, 4, 8] - 5 = [-4, -3, -1, 3]
    np.testing.assert_allclose(seen[-1], [-4.0, -3.0, -1.0, 3.0])


# NOT SETTLED: With process=True and a nonzero mean, does keep_mean mean the function receives the field with the mean still included (True) or removed (False), or does it only control whether the mean is added back to the output? Please state the input and output processing for both values.
