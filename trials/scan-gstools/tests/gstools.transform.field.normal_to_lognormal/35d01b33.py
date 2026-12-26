import numpy as np
import pytest

from gstools.field import Field
from gstools.normalizer import LogNormal
from gstools.transform.field import normal_to_lognormal

POS = np.array([0.0, 1.0, 2.0, 3.0])
VALUES = np.array([0.0, 1.0, -1.0, 2.0])
# exp(0), exp(1), exp(-1), exp(2)
EXPECTED = np.array([1.0, 2.718281828459045, 0.36787944117144233, 7.38905609893065])


def make_field(values=VALUES, **kwargs):
    fld = Field(dim=1, **kwargs)
    # post_process=False stores the values exactly as given
    fld([POS], field=np.array(values, dtype=float), post_process=False)
    return fld


def test_returns_exponential_of_field():
    result = normal_to_lognormal(make_field())
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, EXPECTED)


def test_log_of_known_numbers_is_recovered():
    # exp(ln 2) = 2, exp(ln 3) = 3, exp(ln 0.5) = 0.5, exp(ln 10) = 10
    fld = make_field(np.log([2.0, 3.0, 0.5, 10.0]))
    np.testing.assert_allclose(normal_to_lognormal(fld), [2.0, 3.0, 0.5, 10.0])


def test_structured_2d_field_keeps_shape():
    fld = Field(dim=2)
    values = np.array([[0.0, 1.0, -1.0], [2.0, 0.0, 1.0]])
    fld(
        [np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])],
        field=values.copy(),
        mesh_type="structured",
        post_process=False,
    )
    result = normal_to_lognormal(fld)
    # element-wise exp of the input
    expected = np.array(
        [
            [1.0, 2.718281828459045, 0.36787944117144233],
            [7.38905609893065, 1.0, 2.718281828459045],
        ]
    )
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected)


def test_default_store_overwrites_field():
    fld = make_field()
    result = normal_to_lognormal(fld)
    np.testing.assert_allclose(fld.field, EXPECTED)  # exp(VALUES)
    np.testing.assert_allclose(result, EXPECTED)  # exp(VALUES)


def test_store_false_leaves_field_unchanged():
    fld = make_field()
    result = normal_to_lognormal(fld, store=False)
    np.testing.assert_allclose(result, EXPECTED)  # exp(VALUES)
    np.testing.assert_allclose(fld.field, VALUES)  # untouched input


def test_store_under_given_name():
    fld = make_field()
    result = normal_to_lognormal(fld, store="logn")
    np.testing.assert_allclose(result, EXPECTED)  # exp(VALUES)
    np.testing.assert_allclose(fld.logn, EXPECTED)  # exp(VALUES)
    np.testing.assert_allclose(fld.field, VALUES)  # untouched input


def test_named_input_field_is_transformed():
    fld = make_field([5.0, 5.0, 5.0, 5.0])
    fld.post_field(VALUES.copy(), name="other", process=False)
    result = normal_to_lognormal(fld, field="other", store=False)
    np.testing.assert_allclose(result, EXPECTED)  # exp(VALUES), not exp(5)
    np.testing.assert_allclose(fld.field, [5.0, 5.0, 5.0, 5.0])
    np.testing.assert_allclose(fld.other, VALUES)


def test_process_false_ignores_mean_and_trend():
    fld = make_field(mean=3.0, trend=lambda x: 10.0 * x)
    result = normal_to_lognormal(fld, process=False)
    # no processing: exp(VALUES)
    np.testing.assert_allclose(result, EXPECTED)


@pytest.mark.parametrize("keep_mean", [True, False])
def test_process_without_mean_trend_normalizer(keep_mean):
    result = normal_to_lognormal(make_field(), process=True, keep_mean=keep_mean)
    # nothing to remove or re-apply: exp(VALUES)
    np.testing.assert_allclose(result, EXPECTED)


@pytest.mark.parametrize("keep_mean", [True, False])
def test_process_removes_and_reapplies_trend(keep_mean):
    trend = 10.0 * POS  # [0, 10, 20, 30]
    fld = make_field(trend + VALUES, trend=lambda x: 10.0 * x)
    result = normal_to_lognormal(fld, process=True, keep_mean=keep_mean)
    # exp((trend + VALUES) - trend) + trend = exp(VALUES) + [0, 10, 20, 30]
    expected = np.array(
        [1.0, 12.718281828459045, 20.367879441171443, 37.38905609893065]
    )
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("keep_mean", [True, False])
def test_process_uses_normalizer_and_trend(keep_mean):
    trend = 10.0 * POS  # [0, 10, 20, 30]
    base = np.array([0.5, 1.0, 2.0, 3.0])
    fld = make_field(
        trend + base, trend=lambda x: 10.0 * x, normalizer=LogNormal
    )
    result = normal_to_lognormal(fld, process=True, keep_mean=keep_mean)
    # in: ln((trend + base) - trend) = ln(base)
    # transform: exp(ln(base)) = base
    # out: exp(base) + trend
    #   exp(0.5) + 0  = 1.6487212707001282
    #   exp(1) + 10   = 12.718281828459045
    #   exp(2) + 20   = 27.38905609893065
    #   exp(3) + 30   = 50.085536923187668
    expected = np.array(
        [
            1.6487212707001282,
            12.718281828459045,
            27.38905609893065,
            50.085536923187668,
        ]
    )
    np.testing.assert_allclose(result, expected)


# NOT SETTLED: the effect of keep_mean with a nonzero mean, where process=True could give exp(f) or exp(f - mean) + mean for either reading of "keep the mean". Which output should keep_mean=True and keep_mean=False each produce?
