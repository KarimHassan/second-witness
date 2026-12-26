import numpy as np
import pytest

from gstools.transform.array import array_discrete


def test_arithmetic_thresholds_are_midpoints_of_neighbouring_values():
    values = np.array([1.0, 2.0, 6.0])
    # thresholds: (1 + 2) / 2 = 1.5, (2 + 6) / 2 = 4.0
    field = np.array([-10.0, 1.49, 1.51, 3.99, 4.01, 100.0])
    # below 1.5 -> 1, between 1.5 and 4 -> 2, above 4 -> 6
    expected = np.array([1.0, 1.0, 2.0, 2.0, 6.0, 6.0])
    result = array_discrete(field, values, thresholds="arithmetic")
    np.testing.assert_allclose(result, expected)


def test_default_thresholds_are_arithmetic():
    values = np.array([-4.0, 0.0, 10.0])
    # thresholds: (-4 + 0) / 2 = -2, (0 + 10) / 2 = 5
    field = np.array([-2.1, -1.9, 4.9, 5.1])
    expected = np.array([-4.0, 0.0, 0.0, 10.0])
    result = array_discrete(field, values)
    np.testing.assert_allclose(result, expected)


def test_explicit_thresholds_are_used():
    values = np.array([10.0, 20.0, 30.0])
    thresholds = np.array([-1.0, 2.0])
    field = np.array([-5.0, -1.01, -0.99, 1.99, 2.01, 7.0])
    # below -1 -> 10, between -1 and 2 -> 20, above 2 -> 30
    expected = np.array([10.0, 10.0, 20.0, 20.0, 30.0, 30.0])
    result = array_discrete(field, values, thresholds=thresholds)
    np.testing.assert_allclose(result, expected)


def test_field_shape_is_preserved():
    values = np.array([0.0, 1.0])
    # threshold: (0 + 1) / 2 = 0.5
    field = np.array([[0.0, 1.0, 0.4], [0.6, -3.0, 3.0]])
    expected = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    result = array_discrete(field, values)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected)


def test_output_contains_only_the_given_values():
    values = np.array([-1.5, 0.25, 2.0, 7.0])
    field = np.linspace(-10.0, 12.0, 201)
    result = array_discrete(field, values)
    np.testing.assert_allclose(np.unique(result), values)


def test_equal_thresholds_three_classes_standard_normal():
    values = np.array([1.0, 2.0, 3.0])
    # standard normal quantiles at 1/3 and 2/3: -0.430727, +0.430727
    field = np.array([-2.0, -0.44, -0.42, 0.42, 0.44, 2.0])
    expected = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    result = array_discrete(
        field, values, thresholds="equal", mean=0.0, var=1.0
    )
    np.testing.assert_allclose(result, expected)


def test_equal_thresholds_use_given_mean_and_variance():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    # std = sqrt(4) = 2; quartiles: 10 -/+ 0.674490 * 2 = 8.65102, 11.34898
    # thresholds: 8.65102, 10, 11.34898
    field = np.array([8.64, 8.66, 9.99, 10.01, 11.34, 11.36])
    expected = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 4.0])
    result = array_discrete(
        field, values, thresholds="equal", mean=10.0, var=4.0
    )
    np.testing.assert_allclose(result, expected)


def test_equal_thresholds_default_mean_and_variance_from_field():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    field = np.array([7.0, 8.2, 11.8, 13.0])
    # np.mean = 40 / 4 = 10
    # np.var = (9 + 3.24 + 3.24 + 9) / 4 = 6.12, std = 2.473863
    # thresholds: 10 -/+ 0.674490 * 2.473863 = 8.33140, 11.66860; and 10
    expected = np.array([1.0, 1.0, 4.0, 4.0])
    result = array_discrete(field, values, thresholds="equal")
    np.testing.assert_allclose(result, expected)


def test_equal_thresholds_default_mean_with_given_variance():
    values = np.array([1.0, 2.0])
    field = np.array([0.0, 1.0, 2.0, 9.0])
    # np.mean = 12 / 4 = 3; two equal parts split at the mean = 3
    expected = np.array([1.0, 1.0, 1.0, 2.0])
    result = array_discrete(field, values, thresholds="equal", var=1.0)
    np.testing.assert_allclose(result, expected)


def test_equal_thresholds_default_variance_with_given_mean():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    field = np.array([-3.0, -1.8, 1.8, 3.0])
    # np.var = (9 + 3.24 + 3.24 + 9) / 4 = 6.12, std = 2.473863
    # thresholds with mean 0: -1.66860, 0, 1.66860
    expected = np.array([1.0, 1.0, 4.0, 4.0])
    result = array_discrete(field, values, thresholds="equal", mean=0.0)
    np.testing.assert_allclose(result, expected)


# NOT SETTLED: values given in non-ascending order could be sorted before classing or used in the given order; should "neighbouring" refer to sorted values or to array positions?
