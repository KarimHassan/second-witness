import numpy as np
import pytest

from gstools.field.base import Field

X = np.array([0.0, 1.0, 2.0, 3.0])
VALUES = np.array([-1.0, 0.0, 0.5, 2.0])


def make_field(**kwargs):
    fld = Field(dim=1, **kwargs)
    fld.set_pos([X], "unstructured")
    fld.post_field(VALUES.copy(), name="field", process=False)
    return fld


def test_lognormal_returns_exponential_of_field():
    fld = make_field()
    out = fld.transform("normal_to_lognormal")
    # exp(-1), exp(0)=1, exp(0.5), exp(2)
    np.testing.assert_allclose(out, np.exp([-1.0, 0.0, 0.5, 2.0]))


def test_default_store_overwrites_input_field():
    fld = make_field()
    fld.transform("normal_to_lognormal")
    # in place: "field" becomes exp(VALUES)
    np.testing.assert_allclose(fld.field, np.exp([-1.0, 0.0, 0.5, 2.0]))


def test_store_false_leaves_fields_unchanged():
    fld = make_field()
    out = fld.transform("normal_to_lognormal", store=False)
    # returned: exp(VALUES); stored: still VALUES
    np.testing.assert_allclose(out, np.exp([-1.0, 0.0, 0.5, 2.0]))
    np.testing.assert_allclose(fld.field, [-1.0, 0.0, 0.5, 2.0])
    assert list(fld.field_names) == ["field"]


def test_store_name_saves_under_that_name():
    fld = make_field()
    out = fld.transform("normal_to_lognormal", store="logged")
    # "logged" = exp(VALUES); "field" = VALUES
    np.testing.assert_allclose(out, np.exp([-1.0, 0.0, 0.5, 2.0]))
    np.testing.assert_allclose(fld.logged, np.exp([-1.0, 0.0, 0.5, 2.0]))
    np.testing.assert_allclose(fld.field, [-1.0, 0.0, 0.5, 2.0])
    assert "logged" in fld.field_names


def test_field_argument_selects_input_field():
    fld = make_field()
    fld.post_field(
        np.array([1.0, 2.0, 3.0, 4.0]), name="other", process=False
    )
    out = fld.transform("normal_to_lognormal", field="other")
    # exp(1), exp(2), exp(3), exp(4), written back to "other"
    np.testing.assert_allclose(out, np.exp([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(fld.other, np.exp([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(fld.field, [-1.0, 0.0, 0.5, 2.0])


def test_binary_keyword_arguments_are_forwarded():
    fld = make_field()
    out = fld.transform("binary", divide=0.25, upper=10.0, lower=-10.0)
    # -1 < 0.25, 0 < 0.25 -> -10; 0.5 > 0.25, 2 > 0.25 -> 10
    np.testing.assert_allclose(out, [-10.0, -10.0, 10.0, 10.0])


def test_apply_function_forwards_function():
    fld = make_field()
    out = fld.transform("apply_function", function=np.square)
    # (-1)^2=1, 0^2=0, 0.5^2=0.25, 2^2=4
    np.testing.assert_allclose(out, [1.0, 0.0, 0.25, 4.0])


def test_process_false_ignores_mean_and_trend():
    fld = make_field(mean=3.0, trend=5.0)
    out = fld.transform("apply_function", function=np.square, process=False)
    # raw values squared: 1, 0, 0.25, 4
    np.testing.assert_allclose(out, [1.0, 0.0, 0.25, 4.0])


def test_process_true_removes_and_restores_trend():
    fld = make_field(trend=5.0)
    out = fld.transform("apply_function", function=np.square, process=True)
    # input: VALUES - 5 = [-6, -5, -4.5, -3]
    # squared: [36, 25, 20.25, 9]
    # output: squared + 5 = [41, 30, 25.25, 14]
    np.testing.assert_allclose(out, [41.0, 30.0, 25.25, 14.0])


def test_process_true_identity_round_trips():
    fld = make_field(mean=3.0, trend=5.0)
    out = fld.transform("apply_function", function=lambda v: v, process=True)
    # processing in, identity, processing out returns VALUES
    np.testing.assert_allclose(out, [-1.0, 0.0, 0.5, 2.0])


def test_unknown_method_raises_value_error():
    fld = make_field()
    with pytest.raises(ValueError):
        fld.transform("not_a_transformation")


# NOT SETTLED: with process=True and a nonzero mean, it is unclear whether the transformation sees values with the mean removed or kept; which is intended?
# NOT SETTLED: the accepted `method` strings are not listed (e.g. "lognormal" or "normal_to_lognormal"); which names are valid?
