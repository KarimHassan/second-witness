import numpy as np
import pytest

from filterpy.common.helpers import inv_diagonal


def check(got, expected):
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_one_by_one():
    S = np.array([[4.0]])
    expected = [[0.25]]  # 1/4 = 0.25
    check(inv_diagonal(S), expected)


def test_three_by_three():
    S = np.diag([2.0, 5.0, 8.0])
    expected = [
        [0.5, 0.0, 0.0],    # 1/2 = 0.5
        [0.0, 0.2, 0.0],    # 1/5 = 0.2
        [0.0, 0.0, 0.125],  # 1/8 = 0.125
    ]
    check(inv_diagonal(S), expected)


def test_negative_and_fractional_entries():
    S = np.diag([-4.0, 0.5])
    expected = [
        [-0.25, 0.0],  # 1/(-4) = -0.25
        [0.0, 2.0],    # 1/0.5 = 2
    ]
    check(inv_diagonal(S), expected)


def test_integer_input_gives_float_inverse():
    S = np.array([[2, 0], [0, 4]])
    expected = [
        [0.5, 0.0],   # 1/2 = 0.5, as np.linalg.inv returns
        [0.0, 0.25],  # 1/4 = 0.25
    ]
    check(inv_diagonal(S), expected)


@pytest.mark.parametrize("n", [1, 2, 6])
def test_matches_numpy_inverse(n):
    S = np.diag(np.arange(1, n + 1) * 1.5)
    expected = np.linalg.inv(S)  # documented as identical for diagonal S
    check(inv_diagonal(S), expected)


def test_product_with_input_is_identity():
    S = np.diag([3.0, 7.0, 11.0])
    product = np.dot(S, inv_diagonal(S))
    # S * S^-1 = I
    np.testing.assert_allclose(product, np.eye(3), rtol=1e-12, atol=1e-12)


def test_very_large_input_gives_very_small_result():
    S = np.diag([2e12, 5e12])
    expected = [
        [5e-13, 0.0],  # 1/(2e12) = 5e-13
        [0.0, 2e-13],  # 1/(5e12) = 2e-13
    ]
    check(inv_diagonal(S), expected)


def test_very_small_input_gives_very_large_result():
    S = np.diag([2e-12, 5e-12])
    expected = [
        [5e11, 0.0],  # 1/(2e-12) = 5e11
        [0.0, 2e11],  # 1/(5e-12) = 2e11
    ]
    check(inv_diagonal(S), expected)


def test_widely_different_scales_together():
    S = np.diag([1e-12, 1.0, 1e12])
    expected = [
        [1e12, 0.0, 0.0],   # 1/1e-12 = 1e12
        [0.0, 1.0, 0.0],    # 1/1 = 1
        [0.0, 0.0, 1e-12],  # 1/1e12 = 1e-12
    ]
    check(inv_diagonal(S), expected)


def test_second_call_after_changing_same_array():
    S = np.diag([2.0, 4.0])
    check(inv_diagonal(S), [[0.5, 0.0], [0.0, 0.25]])  # 1/2, 1/4

    S[1, 1] = 10.0
    check(inv_diagonal(S), [[0.5, 0.0], [0.0, 0.1]])  # 1/2, 1/10


def test_second_call_does_not_alter_first_result():
    first = inv_diagonal(np.diag([2.0, 4.0]))
    second = inv_diagonal(np.diag([5.0, 8.0]))
    check(first, [[0.5, 0.0], [0.0, 0.25]])    # 1/2, 1/4
    check(second, [[0.2, 0.0], [0.0, 0.125]])  # 1/5, 1/8


# LOOKS WRONG: the Examples text ends "It just makes the filter run faster, there is", I would expect a complete sentence, because the statement breaks off and whatever caveat or condition it meant to give is missing.
