import numpy as np
import pytest

import gstools as gs
from gstools.transform.field import binary

VALUES = np.array([-10.0, 0.0, 4.0, 4.9, 5.1, 6.0, 20.0])


def make_field(values, mean=0.0, var=3.0, nugget=1.0, **kwargs):
    """Create a Field holding exactly the given values."""
    model = gs.Gaussian(dim=1, var=var, nugget=nugget, len_scale=1.0)
    fld = gs.field.Field(model, mean=mean, **kwargs)
    pos = np.arange(len(values), dtype=float)
    fld(pos, field=np.array(values, dtype=float), post_process=False)
    return fld


def test_defaults_use_mean_and_sqrt_of_sill():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld)
    # sill = var + nugget = 3 + 1 = 4, sqrt = 2
    # divide = 5, upper = 5 + 2 = 7, lower = 5 - 2 = 3
    expected = np.array([3.0, 3.0, 3.0, 3.0, 7.0, 7.0, 7.0])
    np.testing.assert_allclose(result, expected)


def test_defaults_with_negative_mean_and_no_nugget():
    fld = make_field([-9.0, -2.5, -1.5, 8.0], mean=-2.0, var=9.0, nugget=0.0)
    result = binary(fld)
    # sill = 9, sqrt = 3; upper = -2 + 3 = 1, lower = -2 - 3 = -5
    np.testing.assert_allclose(result, [-5.0, -5.0, 1.0, 1.0])


def test_explicit_divide_upper_lower():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld, divide=0.5, upper=100.0, lower=-100.0)
    # only -10 and 0 are below 0.5
    expected = [-100.0, -100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    np.testing.assert_allclose(result, expected)


def test_explicit_divide_keeps_default_upper_and_lower():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld, divide=10.0)
    # upper = 5 + 2 = 7, lower = 5 - 2 = 3; only 20 exceeds 10
    np.testing.assert_allclose(result, [3.0] * 6 + [7.0])


def test_explicit_upper_only():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld, upper=50.0)
    # divide = 5, lower = 5 - 2 = 3
    np.testing.assert_allclose(result, [3.0] * 4 + [50.0] * 3)


def test_explicit_lower_only():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld, lower=-50.0)
    # divide = 5, upper = 5 + 2 = 7
    np.testing.assert_allclose(result, [-50.0] * 4 + [7.0] * 3)


def test_zero_values_for_parameters_are_respected():
    fld = make_field([-1.0, 1.0, 4.0, 6.0], mean=5.0)
    result = binary(fld, divide=0.0, upper=0.0, lower=-1.0)
    # -1 is below 0 -> -1; the others are above 0 -> 0
    np.testing.assert_allclose(result, [-1.0, 0.0, 0.0, 0.0])


def test_default_store_overwrites_field():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld)
    # upper = 7, lower = 3
    expected = [3.0] * 4 + [7.0] * 3
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(fld.field, expected)


def test_store_false_leaves_field_unchanged():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld, store=False)
    # upper = 7, lower = 3
    np.testing.assert_allclose(result, [3.0] * 4 + [7.0] * 3)
    np.testing.assert_allclose(fld.field, VALUES)


def test_store_under_given_name():
    fld = make_field(VALUES, mean=5.0)
    result = binary(fld, store="binary_field")
    # upper = 7, lower = 3
    expected = [3.0] * 4 + [7.0] * 3
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(fld["binary_field"], expected)
    np.testing.assert_allclose(fld.field, VALUES)


def test_field_argument_selects_input_field():
    fld = make_field(VALUES, mean=5.0)
    # first field: 10 where value > 0, else 0 -> [0, 0, 10, 10, 10, 10, 10]
    binary(fld, divide=0.5, upper=10.0, lower=0.0, store="first")
    result = binary(fld, field="first", store=False)
    # divide = 5, upper = 7, lower = 3
    np.testing.assert_allclose(result, [3.0, 3.0] + [7.0] * 5)
    np.testing.assert_allclose(fld.field, VALUES)


def test_process_false_ignores_trend_and_normalizer():
    fld = make_field(
        [0.5, 2.0, 30.0],
        mean=1.0,
        trend=100.0,
        normalizer=gs.normalizer.LogNormal(),
    )
    result = binary(fld, process=False)
    # raw values compared with 1; upper = 1 + 2 = 3, lower = 1 - 2 = -1
    np.testing.assert_allclose(result, [-1.0, 3.0, 3.0])


def test_process_true_removes_and_restores_trend():
    # detrended values: [4, 6, 3, 9]
    fld = make_field([104.0, 106.0, 103.0, 109.0], mean=5.0, trend=100.0)
    result = binary(fld, process=True)
    # upper = 5 + 2 + 100 = 107, lower = 5 - 2 + 100 = 103
    np.testing.assert_allclose(result, [103.0, 107.0, 103.0, 107.0])


def test_process_true_applies_normalizer():
    # normalized (log) values: [0, 2, 0.5, 3]
    values = np.exp([0.0, 2.0, 0.5, 3.0])
    fld = make_field(
        values, mean=1.0, normalizer=gs.normalizer.LogNormal()
    )
    result = binary(fld, process=True)
    # divide = 1, upper = 1 + 2 = 3, lower = 1 - 2 = -1, then exp
    expected = np.exp([-1.0, 3.0, -1.0, 3.0])
    np.testing.assert_allclose(result, expected)


def test_process_true_without_keeping_mean():
    # values minus trend (100) and mean (5): [-1, 1, -2, 4]
    fld = make_field([104.0, 106.0, 103.0, 109.0], mean=5.0, trend=100.0)
    result = binary(
        fld, divide=0.0, upper=2.0, lower=-2.0, process=True, keep_mean=False
    )
    # upper = 2 + 5 + 100 = 107, lower = -2 + 5 + 100 = 103
    np.testing.assert_allclose(result, [103.0, 107.0, 103.0, 107.0])


@pytest.mark.parametrize("mean", [-3.0, 0.0, 12.0])
def test_result_has_only_the_two_default_values(mean):
    values = mean + np.linspace(-4.95, 5.05, 11)
    fld = make_field(values, mean=mean)
    result = binary(fld)
    # sqrt(sill) = 2
    np.testing.assert_allclose(np.unique(result), [mean - 2.0, mean + 2.0])
    assert result.shape == values.shape


# LOOKS WRONG: "the field only has two values" is stated without condition, but I would expect it only without back-processing, since process=True with a spatially varying trend adds different amounts at different points.

# NOT SETTLED: With process=True and keep_mean=False, should the default divide, upper and lower still include fld.mean (although the mean was removed from the input and is restored afterwards), or be centred on zero?
