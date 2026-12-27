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
    expected = np.diag([
        0.5,    # 1/2
        0.2,    # 1/5
        0.125,  # 1/8
    ])
    check(inv_diagonal(S), expected)


def test_entries_below_one():
    S = np.diag([0.5, 0.25])
    expected = np.diag([
        2.0,  # 1/0.5
        4.0,  # 1/0.25
    ])
    check(inv_diagonal(S), expected)


def test_negative_entries():
    S = np.diag([-2.0, 4.0, -0.1])
    expected = np.diag([
        -0.5,   # 1/(-2)
        0.25,   # 1/4
        -10.0,  # 1/(-0.1)
    ])
    check(inv_diagonal(S), expected)


def test_integer_input_gives_float_inverse():
    S = np.array([[2, 0], [0, 4]])
    expected = [
        [0.5, 0.0],   # 1/2
        [0.0, 0.25],  # 1/4
    ]
    check(inv_diagonal(S), expected)


@pytest.mark.parametrize("n", [1, 2, 10, 50])
def test_matches_numpy_inverse(n):
    S = np.diag(np.arange(1, n + 1, dtype=float))
    expected = np.diag(1.0 / np.arange(1, n + 1))  # entry k is 1/k
    check(inv_diagonal(S), expected)
    np.testing.assert_allclose(inv_diagonal(S), np.linalg.inv(S), rtol=1e-6)


def test_very_large_entries_give_very_small_inverse():
    S = np.diag([2e12, 5e12])
    expected = np.diag([
        5e-13,  # 1/(2e12) = 0.5e-12
        2e-13,  # 1/(5e12) = 0.2e-12
    ])
    check(inv_diagonal(S), expected)


def test_very_small_entries_give_very_large_inverse():
    S = np.diag([2e-12, 5e-12])
    expected = np.diag([
        5e11,  # 1/(2e-12) = 0.5e12
        2e11,  # 1/(5e-12) = 0.2e12
    ])
    check(inv_diagonal(S), expected)


def test_mixed_magnitudes():
    S = np.diag([1e-12, 1.0, 1e12])
    expected = np.diag([
        1e12,   # 1/1e-12
        1.0,    # 1/1
        1e-12,  # 1/1e12
    ])
    check(inv_diagonal(S), expected)


def test_second_call_after_in_place_change():
    S = np.diag([2.0, 4.0])
    first = inv_diagonal(S)
    check(first, np.diag([0.5, 0.25]))  # 1/2, 1/4

    S[1, 1] = 10.0
    second = inv_diagonal(S)
    check(second, np.diag([0.5, 0.1]))  # 1/2, 1/10


def test_second_call_with_different_size():
    check(inv_diagonal(np.diag([2.0, 4.0])), np.diag([0.5, 0.25]))  # 1/2, 1/4
    check(inv_diagonal(np.diag([5.0])), [[0.2]])  # 1/5
