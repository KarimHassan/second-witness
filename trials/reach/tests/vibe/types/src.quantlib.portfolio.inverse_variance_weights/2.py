import numpy as np
import pandas as pd
import pytest

from src.quantlib.portfolio import inverse_variance_weights


def test_two_assets_diagonal():
    cov = np.array([[0.04, 0.0], [0.0, 0.16]])
    # 1/0.04 = 25, 1/0.16 = 6.25, sum = 31.25; 25/31.25 = 0.8, 6.25/31.25 = 0.2
    expected = np.array([0.8, 0.2])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_three_assets_diagonal():
    cov = np.diag([1.0, 2.0, 4.0])
    # inverses 1, 0.5, 0.25; sum = 1.75; weights 4/7, 2/7, 1/7
    expected = np.array([4 / 7, 2 / 7, 1 / 7])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_off_diagonal_covariances_do_not_affect_weights():
    cov = np.array(
        [
            [0.04, 0.03, -0.01],
            [0.03, 0.09, 0.02],
            [-0.01, 0.02, 0.36],
        ]
    )
    # inverses 25, 100/9, 25/9; multiply by 9/25: 9, 4, 1; sum = 14
    expected = np.array([9 / 14, 4 / 14, 1 / 14])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_uses_variance_not_standard_deviation():
    cov = np.diag([1.0, 9.0])
    # inverses 1, 1/9; sum = 10/9; weights 0.9, 0.1
    expected = np.array([0.9, 0.1])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_dataframe_input():
    names = ["b", "a", "c"]
    cov = pd.DataFrame(
        [[0.5, 0.1, 0.0], [0.1, 0.25, 0.0], [0.0, 0.0, 1.0]],
        index=names,
        columns=names,
    )
    # inverses 2, 4, 1; sum = 7; weights in the given order 2/7, 4/7, 1/7
    expected = np.array([2 / 7, 4 / 7, 1 / 7])
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_equal_variances_give_equal_weights():
    cov = np.full((4, 4), 0.01) + np.eye(4) * 0.03
    # every variance is 0.04, so each weight is 1/4 = 0.25
    expected = np.full(4, 0.25)
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_single_asset():
    cov = np.array([[0.07]])
    # (1/0.07) / (1/0.07) = 1
    result = inverse_variance_weights(cov)
    assert result.shape == (1,)
    assert result[0] == pytest.approx(1.0)


def test_integer_covariance_matrix():
    cov = np.array([[2, 0], [0, 6]])
    # inverses 1/2, 1/6; sum = 2/3; weights 0.75, 0.25
    expected = np.array([0.75, 0.25])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_result_is_one_dimensional_non_negative_and_sums_to_one():
    cov = np.array([[0.02, -0.005, 0.001], [-0.005, 0.05, 0.0], [0.001, 0.0, 0.11]])
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    assert np.all(result >= 0)
    # normalized weights: sum = 1
    assert result.sum() == pytest.approx(1.0)


def test_scaling_covariance_leaves_weights_unchanged():
    cov = np.diag([0.0001, 0.0004]) * 252
    # common factor cancels: inverses in ratio 4:1, weights 0.8, 0.2
    expected = np.array([0.8, 0.2])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_input_is_not_modified():
    cov = np.array([[0.04, 0.01], [0.01, 0.16]])
    original = cov.copy()
    inverse_variance_weights(cov)
    np.testing.assert_array_equal(cov, original)
