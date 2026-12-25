import numpy as np
import pandas as pd
import pytest

from src.quantlib.portfolio import inverse_variance_weights


def test_two_assets_diagonal():
    cov = np.array([[0.04, 0.0], [0.0, 0.16]])
    # 1/0.04 = 25, 1/0.16 = 6.25, sum = 31.25
    # w = [25/31.25, 6.25/31.25] = [0.8, 0.2]
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.8, 0.2])


def test_three_assets_diagonal():
    cov = np.diag([1.0, 2.0, 4.0])
    # inverses = [1, 0.5, 0.25], sum = 1.75
    # w = [4/7, 2/7, 1/7]
    np.testing.assert_allclose(
        inverse_variance_weights(cov), [4 / 7, 2 / 7, 1 / 7]
    )


def test_off_diagonal_covariances_do_not_affect_weights():
    cov = np.array(
        [
            [0.04, 0.03, -0.01],
            [0.03, 0.09, 0.02],
            [-0.01, 0.02, 0.36],
        ]
    )
    # inverses = [25, 100/9, 25/9]; in ninths: [225, 100, 25], sum = 350
    # w = [225/350, 100/350, 25/350] = [9/14, 2/7, 1/14]
    np.testing.assert_allclose(
        inverse_variance_weights(cov), [9 / 14, 2 / 7, 1 / 14]
    )


def test_dataframe_input():
    names = ["a", "b"]
    cov = pd.DataFrame([[1.0, 0.5], [0.5, 3.0]], index=names, columns=names)
    # inverses = [1, 1/3], sum = 4/3
    # w = [1/(4/3), (1/3)/(4/3)] = [0.75, 0.25]
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    np.testing.assert_allclose(result, [0.75, 0.25])


def test_equal_variances_give_equal_weights():
    cov = np.full((4, 4), 0.01) + np.eye(4) * 0.03
    # every variance = 0.01 + 0.03 = 0.04, so each w = 25/(4*25) = 0.25
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.25] * 4)


def test_single_asset():
    cov = np.array([[0.07]])
    # w = (1/0.07)/(1/0.07) = 1
    result = inverse_variance_weights(cov)
    assert result.shape == (1,)
    np.testing.assert_allclose(result, [1.0])


def test_small_variances():
    cov = np.diag([1e-8, 3e-8])
    # inverses = [1e8, 1e8/3], sum = 4e8/3
    # w = [3/4, 1/4]
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.75, 0.25])


@pytest.mark.parametrize("scale", [0.001, 1.0, 252.0])
def test_scaling_covariance_leaves_weights_unchanged(scale):
    cov = np.array([[2.0, 0.3], [0.3, 8.0]]) * scale
    # inverses are proportional to [1/2, 1/8] = [4, 1]/8, so w = [0.8, 0.2]
    np.testing.assert_allclose(inverse_variance_weights(cov), [0.8, 0.2])


def test_output_is_normalized_non_negative_1d_array():
    cov = np.diag([0.5, 0.1, 2.0, 0.25, 1.0])
    # inverses = [2, 10, 0.5, 4, 1], sum = 17.5
    # w = [4/35, 20/35, 1/35, 8/35, 2/35]
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    assert result.shape == (5,)
    assert np.all(result >= 0)
    assert result.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(
        result, [4 / 35, 20 / 35, 1 / 35, 8 / 35, 2 / 35]
    )
