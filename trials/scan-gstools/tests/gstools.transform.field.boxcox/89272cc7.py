import numpy as np
import pytest

import gstools as gs
from gstools.transform.field import boxcox

POS = np.array([0.0, 1.0, 2.0, 3.0])
VALUES = np.array([-0.5, 0.0, 1.0, 1.5])


def make_field(values=VALUES, name="field", **kwargs):
    fld = gs.field.Field(gs.Gaussian(dim=1), **kwargs)
    fld([POS], field=np.array(values, dtype=float), post_process=False)
    if name != "field":
        fld.post_field(
            np.array(values, dtype=float), name=name, process=False
        )
    return fld


def test_default_parameters():
    # lmbda=1, shift=0: (1*y + 1)^(1/1) = y + 1
    # [-0.5+1, 0+1, 1+1, 1.5+1]
    expected = [0.5, 1.0, 2.0, 2.5]
    result = boxcox(make_field())
    np.testing.assert_allclose(result, expected)


def test_lambda_zero_is_lognormal():
    # lmbda=0: exp(y)
    expected = [np.exp(-0.5), np.exp(0.0), np.exp(1.0), np.exp(1.5)]
    result = boxcox(make_field(), lmbda=0)
    np.testing.assert_allclose(result, expected)


def test_lambda_half():
    # (0.5*y + 1)^(1/0.5) = (0.5*y + 1)^2
    # [0.75^2, 1^2, 1.5^2, 1.75^2]
    expected = [0.5625, 1.0, 2.25, 3.0625]
    result = boxcox(make_field(), lmbda=0.5)
    np.testing.assert_allclose(result, expected)


def test_lambda_two():
    # (2*y + 1)^(1/2)
    # y = [0, 1.5, 4, 12] -> sqrt([1, 4, 9, 25])
    expected = [1.0, 2.0, 3.0, 5.0]
    result = boxcox(make_field([0.0, 1.5, 4.0, 12.0]), lmbda=2)
    np.testing.assert_allclose(result, expected)


def test_negative_lambda():
    # (-1*y + 1)^(1/-1) = 1 / (1 - y)
    # y = [-1, 0, 0.5, 0.75] -> [1/2, 1/1, 1/0.5, 1/0.25]
    expected = [0.5, 1.0, 2.0, 4.0]
    result = boxcox(make_field([-1.0, 0.0, 0.5, 0.75]), lmbda=-1)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("lmbda", [-0.4, 0.3, 1.0, 2.0])
def test_forward_boxcox_recovers_input(lmbda):
    # forward Box-Cox: (x^lmbda - 1) / lmbda must give back y
    y = np.array([-0.4, 0.0, 0.7, 1.2])
    result = boxcox(make_field(y), lmbda=lmbda)
    np.testing.assert_allclose(
        (result**lmbda - 1) / lmbda, y, rtol=1e-10, atol=1e-12
    )


def test_shift_applied_before_transformation():
    # (0.5*(y + 1) + 1)^2, y + 1 = [0.5, 1, 2, 2.5]
    # [1.25^2, 1.5^2, 2^2, 2.25^2]
    expected = [1.5625, 2.25, 4.0, 5.0625]
    result = boxcox(make_field(), lmbda=0.5, shift=1.0)
    np.testing.assert_allclose(result, expected)


def test_shift_with_lambda_zero():
    # exp(y + 2)
    expected = [np.exp(1.5), np.exp(2.0), np.exp(3.0), np.exp(3.5)]
    result = boxcox(make_field(), lmbda=0, shift=2.0)
    np.testing.assert_allclose(result, expected)


def test_store_true_overwrites_field():
    fld = make_field()
    result = boxcox(fld, lmbda=0)
    np.testing.assert_allclose(fld.field, np.exp(VALUES))
    np.testing.assert_allclose(result, np.exp(VALUES))


def test_store_false_leaves_field_unchanged():
    fld = make_field()
    result = boxcox(fld, lmbda=0, store=False)
    np.testing.assert_allclose(result, np.exp(VALUES))
    np.testing.assert_allclose(fld.field, VALUES)


def test_store_under_given_name():
    fld = make_field()
    result = boxcox(fld, lmbda=0, store="transformed")
    np.testing.assert_allclose(result, np.exp(VALUES))
    np.testing.assert_allclose(fld.transformed, np.exp(VALUES))
    np.testing.assert_allclose(fld.field, VALUES)


def test_named_input_field():
    fld = make_field(name="other")
    fld.post_field(np.zeros(4), name="field", process=False)
    result = boxcox(fld, lmbda=0, field="other")
    np.testing.assert_allclose(result, np.exp(VALUES))
    np.testing.assert_allclose(fld.other, np.exp(VALUES))
    np.testing.assert_allclose(fld.field, np.zeros(4))


def test_process_false_ignores_mean_and_trend():
    fld = make_field(mean=3.0, trend=lambda x: 2.0 * x)
    # only the transformation itself: exp(y)
    result = boxcox(fld, lmbda=0, process=False)
    np.testing.assert_allclose(result, np.exp(VALUES))


def test_process_true_without_mean_trend_normalizer():
    # nothing to process: exp(y)
    result = boxcox(make_field(), lmbda=0, process=True)
    np.testing.assert_allclose(result, np.exp(VALUES))


def test_process_true_handles_trend_on_input_and_output():
    # trend t = 2*x = [0, 2, 4, 6]
    # input field = y + t; remove t, transform, add t: exp(y) + t
    trend = np.array([0.0, 2.0, 4.0, 6.0])
    fld = make_field(VALUES + trend, trend=lambda x: 2.0 * x)
    result = boxcox(fld, lmbda=0, process=True)
    np.testing.assert_allclose(result, np.exp(VALUES) + trend)


# LOOKS WRONG: `shift` is said to shift the field before this (inverse) transformation, I would expect it to be subtracted after it, x = (lmbda*y + 1)^(1/lmbda) - shift, because inverting the two-parameter Box-Cox ((x + shift)^lmbda - 1)/lmbda gives that.

# NOT SETTLED: With process=True and a nonzero mean, does keep_mean=True transform the field with the mean still included, and does keep_mean=False add the mean back to the output or drop it?
