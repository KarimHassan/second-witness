import numpy as np
import pytest

from skrf.mathFunctions import neuman


def test_zero_integer():
    # delta(0) selects the zero term: 2 - 1 = 1
    assert neuman(0) == 1


def test_zero_float():
    # 2 - 1 = 1
    assert neuman(0.0) == 1


@pytest.mark.parametrize("x", [1, 2, 3, 10, 1000])
def test_positive_integers(x):
    # x != 0, so delta = 0: 2 - 0 = 2
    assert neuman(x) == 2


@pytest.mark.parametrize("x", [-1, -7])
def test_negative_integers(x):
    # x != 0: 2 - 0 = 2
    assert neuman(x) == 2


@pytest.mark.parametrize("x", [0.001, 0.5, -0.5, 1.5, 1e9])
def test_nonzero_reals(x):
    # x != 0: 2 - 0 = 2
    assert neuman(x) == 2


def test_array_input():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    # [2-0, 2-0, 2-1, 2-0, 2-0] = [2, 2, 1, 2, 2]
    np.testing.assert_array_equal(neuman(x), np.array([2, 2, 1, 2, 2]))


def test_list_input():
    # [2-1, 2-0, 2-0] = [1, 2, 2]
    np.testing.assert_array_equal(neuman([0, 1, 2]), np.array([1, 2, 2]))


def test_multiple_zeros():
    x = np.array([0, 3, 0])
    # [2-1, 2-0, 2-1] = [1, 2, 1]
    np.testing.assert_array_equal(neuman(x), np.array([1, 2, 1]))


def test_two_dimensional_shape_and_values():
    x = np.array([[0, 1], [2, 0]])
    y = np.asarray(neuman(x))
    assert y.shape == (2, 2)
    # [[2-1, 2-0], [2-0, 2-1]] = [[1, 2], [2, 1]]
    np.testing.assert_array_equal(y, np.array([[1, 2], [2, 1]]))


def test_real_output():
    y = neuman(np.array([0.0, 1.0]))
    assert np.isrealobj(y)
    # [2-1, 2-0] = [1, 2]
    np.testing.assert_array_equal(y, np.array([1, 2]))


# LOOKS WRONG: delta is called the "Dirac function", I would expect the Kronecker delta (1 at x = 0, else 0), since the Dirac delta is unbounded at 0 and 2 - delta(0) would not be the Neumann number 1.
