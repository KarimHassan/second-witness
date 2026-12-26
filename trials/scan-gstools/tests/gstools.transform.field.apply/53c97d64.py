import gstools as gs
import numpy as np
import pytest
from gstools import transform as tf
from gstools.transform.field import apply

POS = np.arange(6.0)
VALUES = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
BINARY = {"divide": 0.0, "lower": -1.0, "upper": 3.0}
# VALUES < 0 -> lower = -1, VALUES > 0 -> upper = 3
BINARY_EXPECTED = np.array([-1.0, -1.0, -1.0, 3.0, 3.0, 3.0])


def make_field(values=VALUES, **kwargs):
    fld = gs.field.Field(gs.Gaussian(dim=1, var=1.0, len_scale=1.0), **kwargs)
    fld(POS, field=np.array(values, dtype=float), post_process=False)
    return fld


def test_binary_returns_two_valued_array():
    fld = make_field()
    result = apply(fld, "binary", **BINARY)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, BINARY_EXPECTED)


def test_store_true_overwrites_field_inplace():
    fld = make_field()
    apply(fld, "binary", store=True, **BINARY)
    np.testing.assert_allclose(fld.field, BINARY_EXPECTED)


def test_store_false_leaves_field_unchanged():
    fld = make_field()
    result = apply(fld, "binary", store=False, **BINARY)
    np.testing.assert_allclose(result, BINARY_EXPECTED)
    np.testing.assert_allclose(fld.field, VALUES)


def test_store_name_saves_under_that_name():
    fld = make_field()
    result = apply(fld, "binary", store="transformed", **BINARY)
    np.testing.assert_allclose(result, BINARY_EXPECTED)
    np.testing.assert_allclose(fld["transformed"], BINARY_EXPECTED)
    np.testing.assert_allclose(fld.field, VALUES)


def test_named_input_field_is_transformed_inplace():
    fld = make_field()
    # other = -VALUES = [2, 1, 0.5, -0.5, -1, -2]
    fld.post_field(-VALUES, name="other", process=False)
    result = apply(fld, "binary", field="other", **BINARY)
    # positive -> 3, negative -> -1
    expected = np.array([3.0, 3.0, 3.0, -1.0, -1.0, -1.0])
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(fld["other"], expected)
    np.testing.assert_allclose(fld.field, VALUES)


def test_normal_to_lognormal_is_exponential():
    fld = make_field()
    result = apply(fld, "normal_to_lognormal")
    # if X is normal, exp(X) is log-normal
    np.testing.assert_allclose(result, np.exp(VALUES))


def test_process_false_ignores_mean_and_trend():
    fld = make_field(mean=10.0, trend=lambda x: x)
    result = apply(fld, "binary", process=False, **BINARY)
    # the stored values are used directly
    np.testing.assert_allclose(result, BINARY_EXPECTED)


def test_process_true_handles_mean():
    # stored = VALUES + mean
    fld = make_field(VALUES + 10.0, mean=10.0)
    result = apply(fld, "binary", process=True, **BINARY)
    # remove mean -> VALUES, transform, add mean: -1+10 = 9, 3+10 = 13
    expected = np.array([9.0, 9.0, 9.0, 13.0, 13.0, 13.0])
    np.testing.assert_allclose(result, expected)


def test_process_true_handles_trend():
    # stored = VALUES + trend, trend(x) = 2x
    fld = make_field(VALUES + 2.0 * POS, trend=lambda x: 2.0 * x)
    result = apply(fld, "binary", process=True, **BINARY)
    # BINARY_EXPECTED + [0, 2, 4, 6, 8, 10] = [-1, 1, 3, 9, 11, 13]
    expected = np.array([-1.0, 1.0, 3.0, 9.0, 11.0, 13.0])
    np.testing.assert_allclose(result, expected)


def test_process_true_handles_normalizer():
    # LogNormal normalizer: stored data = exp(normal values)
    fld = make_field(np.exp(VALUES), normalizer=gs.normalizer.LogNormal)
    result = apply(fld, "binary", process=True, **BINARY)
    # log -> VALUES, transform, exp -> exp(-1) or exp(3)
    np.testing.assert_allclose(result, np.exp(BINARY_EXPECTED))


@pytest.mark.parametrize(
    "method, function, kwargs",
    [
        ("binary", tf.binary, BINARY),
        ("discrete", tf.discrete, {"values": [-1.0, 0.0, 1.0]}),
        ("boxcox", tf.boxcox, {"lmbda": 0.5, "shift": 3.0}),
        ("zinnharvey", tf.zinnharvey, {"conn": "low"}),
        ("normal_to_lognormal", tf.normal_to_lognormal, {}),
        ("normal_to_uniform", tf.normal_to_uniform, {}),
        ("normal_force_moments", tf.normal_force_moments, {}),
    ],
)
def test_apply_matches_selected_method(method, function, kwargs):
    result = apply(make_field(), method, **kwargs)
    expected = function(make_field(), **kwargs)
    np.testing.assert_allclose(result, expected)


def test_unknown_method_raises_value_error():
    fld = make_field()
    with pytest.raises(ValueError):
        apply(fld, "no_such_transformation")


# NOT SETTLED: the accepted `method` strings are not listed (these tests assume the names in gstools.transform; e.g. "function" vs "apply_function" is left untested); which exact strings are valid?
