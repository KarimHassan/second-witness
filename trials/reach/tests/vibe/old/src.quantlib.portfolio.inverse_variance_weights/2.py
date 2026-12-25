import numpy as np
import pandas as pd
import pytest

from src.quantlib.portfolio import inverse_variance_weights


def test_two_assets_diagonal():
    cov = np.array([[0.04, 0.0], [0.0, 0.09]])
    # 1/0.04 = 25, 1/0.09 = 100/9, sum = 325/9
    # w1 = 25 / (325/9) = 9/13, w2 = (100/9) / (325/9) = 4/13
    expected = np.array([9 / 13, 4 / 13])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_three_assets_diagonal():
    cov = np.diag([1.0, 2.0, 4.0])
    # inverses 1, 0.5, 0.25, sum = 1.75
    # weights = 1/1.75 = 4/7, 0.5/1.75 = 2/7, 0.25/1.75 = 1/7
    expected = np.array([4 / 7, 2 / 7, 1 / 7])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_off_diagonal_covariances_do_not_enter_formula():
    cov = np.array(
        [
            [0.04, 0.03, -0.01],
            [0.03, 0.09, 0.02],
            [-0.01, 0.02, 0.16],
        ]
    )
    # inverses 25, 100/9, 25/4; multiply by 36: 900, 400, 225; sum = 1525
    # weights = 900/1525 = 36/61, 400/1525 = 16/61, 225/1525 = 9/61
    expected = np.array([36 / 61, 16 / 61, 9 / 61])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_dataframe_input_keeps_column_order():
    labels = ["z", "a", "m"]
    cov = pd.DataFrame(np.diag([4.0, 1.0, 2.0]), index=labels, columns=labels)
    # inverses 0.25, 1, 0.5, sum = 1.75
    # weights = 1/7, 4/7, 2/7
    expected = np.array([1 / 7, 4 / 7, 2 / 7])
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_integer_covariance_matrix():
    cov = np.array([[1, 0], [0, 4]])
    # inverses 1, 0.25, sum = 1.25; weights = 1/1.25 = 0.8, 0.25/1.25 = 0.2
    expected = np.array([0.8, 0.2])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_equal_variances_give_equal_weights():
    cov = np.full((4, 4), 0.01) + np.eye(4) * 0.03
    # every variance is 0.04, so each weight = 25 / (4 * 25) = 0.25
    expected = np.full(4, 0.25)
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_single_asset():
    cov = np.array([[0.05]])
    # (1/0.05) / (1/0.05) = 1
    result = inverse_variance_weights(cov)
    assert result.shape == (1,)
    assert result[0] == pytest.approx(1.0)


def test_output_is_one_dimensional_non_negative_and_sums_to_one():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 6))
    cov = a.T @ a / 49
    result = inverse_variance_weights(cov)
    assert isinstance(result, np.ndarray)
    assert result.shape == (6,)
    assert np.all(result >= 0)
    assert result.sum() == pytest.approx(1.0, abs=1e-12)
    inv = 1.0 / np.diag(cov)  # 1/sigma_i^2
    np.testing.assert_allclose(result, inv / inv.sum(), rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-8, 252.0, 1e8])
def test_weights_unchanged_by_scaling_covariance(scale):
    cov = np.diag([0.04, 0.09]) * scale
    # the common factor cancels, leaving 9/13 and 4/13
    expected = np.array([9 / 13, 4 / 13])
    np.testing.assert_allclose(inverse_variance_weights(cov), expected, rtol=1e-12)


def test_input_is_not_modified():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    original = cov.copy()
    inverse_variance_weights(cov)
    np.testing.assert_array_equal(cov, original)
