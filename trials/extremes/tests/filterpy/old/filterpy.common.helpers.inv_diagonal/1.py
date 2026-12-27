import numpy as np
import pytest

from filterpy.common.helpers import inv_diagonal


def assert_close(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_1x1():
    S = np.array([[4.0]])
    expected = np.array([[0.25]])  # 1/4 = 0.25
    assert_close(inv_diagonal(S), expected)


def test_3x3_known_values():
    S = np.diag([2.0, 4.0, 5.0])
    expected = np.array([
        [0.5, 0.0, 0.0],   # 1/2 = 0.5
        [0.0, 0.25, 0.0],  # 1/4 = 0.25
        [0.0, 0.0, 0.2],   # 1/5 = 0.2
    ])
    assert_close(inv_diagonal(S), expected)


def test_identity_is_its_own_inverse():
    S = np.eye(4)
    expected = np.eye(4)  # 1/1 = 1 on each diagonal entry
    assert_close(inv_diagonal(S), expected)


def test_negative_entries():
    S = np.diag([-2.0, 8.0, -0.5])
    # 1/-2 = -0.5, 1/8 = 0.125, 1/-0.5 = -2
    expected = np.diag([-0.5, 0.125, -2.0])
    assert_close(inv_diagonal(S), expected)


def test_widely_different_magnitudes():
    S = np.diag([1e-8, 1.0, 1e8])
    # 1/1e-8 = 1e8, 1/1 = 1, 1/1e8 = 1e-8
    expected = np.diag([1e8, 1.0, 1e-8])
    assert_close(inv_diagonal(S), expected)


def test_integer_input_gives_non_truncated_inverse():
    S = np.array([[2, 0], [0, 4]])
    # 1/2 = 0.5, 1/4 = 0.25; np.linalg.inv returns floats for integer input
    expected = np.array([[0.5, 0.0], [0.0, 0.25]])
    assert_close(inv_diagonal(S), expected)


def test_complex_diagonal():
    S = np.diag([2j, 1 + 1j])
    # 1/(2j) = -0.5j, 1/(1+1j) = (1-1j)/2 = 0.5-0.5j
    expected = np.diag([-0.5j, 0.5 - 0.5j])
    assert_close(inv_diagonal(S), expected)


@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_matches_numpy_inv(n):
    S = np.diag(np.arange(1, n + 1) * 0.7)
    expected = np.linalg.inv(S)  # documented as identical for diagonal S
    assert_close(inv_diagonal(S), expected)


def test_product_with_input_is_identity():
    S = np.diag([3.0, 7.0, 11.0])
    expected = np.eye(3)  # S * S^-1 = I, e.g. 3 * (1/3) = 1
    np.testing.assert_allclose(S @ inv_diagonal(S), expected, rtol=1e-12, atol=1e-15)
