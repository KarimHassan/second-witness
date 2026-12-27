import numpy as np
import pytest
from numpy.testing import assert_allclose

from filterpy.common.helpers import inv_diagonal


def check(actual, expected):
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_1x1():
    S = np.array([[4.0]])
    expected = np.array([[0.25]])  # 1/4 = 0.25
    check(inv_diagonal(S), expected)


def test_3x3_distinct_values():
    S = np.diag([2.0, 5.0, 8.0])
    # 1/2 = 0.5, 1/5 = 0.2, 1/8 = 0.125
    expected = np.diag([0.5, 0.2, 0.125])
    check(inv_diagonal(S), expected)


def test_negative_and_fractional_values():
    S = np.diag([-4.0, 0.5, -0.1])
    # 1/-4 = -0.25, 1/0.5 = 2, 1/-0.1 = -10
    expected = np.diag([-0.25, 2.0, -10.0])
    check(inv_diagonal(S), expected)


def test_integer_input_gives_float_inverse():
    S = np.array([[2, 0], [0, 4]])
    # 1/2 = 0.5, 1/4 = 0.25, with no integer truncation
    expected = np.array([[0.5, 0.0], [0.0, 0.25]])
    check(inv_diagonal(S), expected)


def test_widely_different_magnitudes():
    S = np.diag([1e-8, 1.0, 1e8])
    # 1/1e-8 = 1e8, 1/1 = 1, 1/1e8 = 1e-8
    expected = np.diag([1e8, 1.0, 1e-8])
    check(inv_diagonal(S), expected)


@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_matches_numpy_inverse(n):
    S = np.diag(np.arange(1, n + 1) * 1.5)
    # documented as identical to np.linalg.inv for diagonal input
    check(inv_diagonal(S), np.linalg.inv(S))


@pytest.mark.parametrize("n", [1, 4, 10])
def test_product_with_input_is_identity(n):
    S = np.diag(np.linspace(0.5, 7.0, n))
    S_inv = np.asarray(inv_diagonal(S))
    # S * S^-1 = I by the definition of an inverse
    assert_allclose(S @ S_inv, np.eye(n), rtol=0, atol=1e-12)
    assert_allclose(S_inv @ S, np.eye(n), rtol=0, atol=1e-12)
