import numpy as np
import pytest

import gstools as gs
from gstools.transform.field import discrete

DATA = np.array([-5.0, 0.5, 1.5, 5.9, 6.1, 100.0])
VALUES = np.array([0.0, 2.0, 10.0])
# arithmetic thresholds: (0 + 2) / 2 = 1, (2 + 10) / 2 = 6
# -5 < 1 -> 0; 0.5 < 1 -> 0; 1 < 1.5 < 6 -> 2; 1 < 5.9 < 6 -> 2;
# 6.1 > 6 -> 10; 100 > 6 -> 10
EXPECTED = np.array([0.0, 0.0, 2.0, 2.0, 10.0, 10.0])


def make_field(data, name="field", **kwargs):
    fld = gs.field.Field(gs.Gaussian(dim=1, var=1.0), **kwargs)
    fld.set_pos(np.arange(len(data), dtype=float), "unstructured")
    fld.post_field(np.array(data, dtype=float), name=name, process=False)
    return fld


def test_default_thresholds_are_arithmetic():
    result = discrete(make_field(DATA), VALUES)
    np.testing.assert_allclose(result, EXPECTED)


def test_explicit_arithmetic_keyword():
    result = discrete(make_field(DATA), VALUES, thresholds="arithmetic")
    np.testing.assert_allclose(result, EXPECTED)


def test_returns_ndarray_of_same_shape():
    result = discrete(make_field(DATA), VALUES)
    assert isinstance(result, np.ndarray)
    assert result.shape == DATA.shape


def test_two_values_use_their_midpoint():
    data = [-10.0, 2.9, 3.1, 10.0]
    # threshold: (-1 + 7) / 2 = 3
    expected = [-1.0, -1.0, 7.0, 7.0]
    result = discrete(make_field(data), np.array([-1.0, 7.0]))
    np.testing.assert_allclose(result, expected)


def test_explicit_thresholds():
    data = [-2.0, -0.5, 3.9, 4.1]
    # classes: below -1 -> 1; between -1 and 4 -> 2; above 4 -> 3
    expected = [1.0, 2.0, 2.0, 3.0]
    result = discrete(
        make_field(data),
        np.array([1.0, 2.0, 3.0]),
        thresholds=np.array([-1.0, 4.0]),
    )
    np.testing.assert_allclose(result, expected)


def test_equal_thresholds_give_only_given_values_in_order():
    data = np.linspace(-3.0, 3.0, 101)
    result = discrete(make_field(data), VALUES, thresholds="equal")
    assert result.shape == data.shape
    assert np.all(np.isin(result, VALUES))
    # increasing input cannot move to a lower class
    assert np.all(np.diff(result) >= 0)


def test_store_true_overwrites_field():
    fld = make_field(DATA)
    discrete(fld, VALUES, store=True)
    np.testing.assert_allclose(fld.field, EXPECTED)


def test_store_false_leaves_field_unchanged():
    fld = make_field(DATA)
    result = discrete(fld, VALUES, store=False)
    np.testing.assert_allclose(result, EXPECTED)
    np.testing.assert_allclose(fld.field, DATA)


def test_store_under_given_name():
    fld = make_field(DATA)
    discrete(fld, VALUES, store="classes")
    np.testing.assert_allclose(fld["classes"], EXPECTED)
    np.testing.assert_allclose(fld.field, DATA)


def test_transforms_named_field():
    fld = make_field(DATA, name="other")
    result = discrete(fld, VALUES, field="other")
    np.testing.assert_allclose(result, EXPECTED)
    np.testing.assert_allclose(fld["other"], EXPECTED)


def test_process_false_ignores_trend():
    fld = make_field(DATA, trend=lambda x: 10.0 * x)
    result = discrete(fld, VALUES, process=False)
    np.testing.assert_allclose(result, EXPECTED)


def test_process_true_removes_and_restores_trend():
    # positions 0..5, trend = 10 * x = 0, 10, 20, 30, 40, 50
    trend = 10.0 * np.arange(6)
    fld = make_field(DATA + trend, trend=lambda x: 10.0 * x)
    result = discrete(fld, VALUES, process=True)
    # discretized detrended data plus trend:
    # 0+0, 0+10, 2+20, 2+30, 10+40, 10+50
    expected = [0.0, 10.0, 22.0, 32.0, 50.0, 60.0]
    np.testing.assert_allclose(result, expected)


# NOT SETTLED: "equal" says "divide the field into equal parts" without a formula; does it mean equal value-range intervals, equal empirical quantiles of the data, or equal probability under an assumed distribution (and with which mean and variance)?
# NOT SETTLED: with process=True and a nonzero mean, does keep_mean=True leave the mean in the values being discretized, or remove it first and add it back to the output (and does keep_mean=False drop it from the result)?
