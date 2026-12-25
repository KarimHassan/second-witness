import numpy as np
import pandas as pd
import pytest

from src.quantlib.portfolio import inverse_variance_weights


def test_two_assets_diagonal():
    cov = np.array([[1.0, 0.0], [0.0, 4.0]])
    # 1/var = [1, 0.25], sum = 1.25, weights = [1/1.25, 0.25/1.25] = [0.8, 0.2]
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.8, 0.2])


def test_three_assets_diagonal():
    cov = np.diag([1.0, 2.0, 4.0])
    # 1/var = [1, 0.5, 0.25], sum = 1.75, weights = [4/7, 2/7, 1/7]
    np.testing.assert_allclose(inverse_variance_weights(cov), [4 / 7, 2 / 7, 1 / 7])


def test_small_variances():
    cov = np.diag([0.04, 0.09])
    # 1/var = [25, 100/9], sum = 325/9, weights = [225/325, 100/325] = [9/13, 4/13]
    np.testing.assert_allclose(inverse_variance_weights(cov), [9 / 13, 4 / 13])


@pytest.mark.parametrize("off_diagonal", [1.5, -1.5, 0.0])
def test_covariances_do_not_enter_formula(off_diagonal):
    cov = np.array([[1.0, off_diagonal], [off_diagonal, 4.0]])
    # formula uses only variances: [1, 0.25] / 1.25 = [0.8, 0.2]
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.8, 0.2])


def test_dataframe_input():
    names = ["a", "b", "c"]
    cov = pd.DataFrame(
        [[2.0, 0.3, 0.1], [0.3, 4.0, 0.2], [0.1, 0.2, 8.0]],
        index=names,
        columns=names,
    )
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    # 1/var = [0.5, 0.25, 0.125], sum = 0.875, weights = [4/7, 2/7, 1/7]
    np.testing.assert_allclose(result, [4 / 7, 2 / 7, 1 / 7])


def test_integer_matrix():
    cov = np.array([[1, 0], [0, 3]])
    # 1/var = [1, 1/3], sum = 4/3, weights = [3/4, 1/4]
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.75, 0.25])


def test_equal_variances_give_equal_weights():
    cov = 0.5 * np.eye(4)
    # 1/var = [2, 2, 2, 2], sum = 8, each weight = 2/8 = 0.25
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.25] * 4)


def test_single_asset():
    cov = np.array([[0.07]])
    # (1/0.07) / (1/0.07) = 1
    np.testing.assert_allclose(inverse_variance_weights(cov), [1.0])


def test_scaling_covariance_leaves_weights_unchanged():
    cov = np.diag([1.0, 4.0]) * 1e-6
    # common factor cancels: [1e6, 0.25e6] / 1.25e6 = [0.8, 0.2]
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.8, 0.2])


def test_output_is_one_dimensional_nonnegative_and_normalized():
    cov = np.array([[0.10, 0.02, -0.01], [0.02, 0.20, 0.03], [-0.01, 0.03, 0.40]])
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    assert np.all(result >= 0)
    assert result.sum() == pytest.approx(1.0)
    # 1/var = [10, 5, 2.5], sum = 17.5, weights = [4/7, 2/7, 1/7]
    np.testing.assert_allclose(result, [4 / 7, 2 / 7, 1 / 7])
