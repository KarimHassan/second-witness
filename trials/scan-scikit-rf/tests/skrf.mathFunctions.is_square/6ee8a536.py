import numpy as np
import pytest

from skrf.mathFunctions import is_square


@pytest.mark.parametrize("n", [1, 2, 3, 4, 10])
def test_square_matrix_is_square(n):
    mat = np.zeros((n, n))
    assert is_square(mat)  # rows n == columns n, so True


@pytest.mark.parametrize(
    "rows, cols",
    [
        (1, 2),  # 1 != 2, so False
        (2, 1),  # 2 != 1, so False
        (2, 3),  # 2 != 3, so False
        (3, 2),  # 3 != 2, so False
        (4, 7),  # 4 != 7, so False
        (10, 9),  # 10 != 9, so False
    ],
)
def test_rectangular_matrix_is_not_square(rows, cols):
    mat = np.zeros((rows, cols))
    assert not is_square(mat)


@pytest.mark.parametrize("dtype", [bool, int, float, complex])
def test_square_result_does_not_depend_on_dtype(dtype):
    mat = np.ones((3, 3), dtype=dtype)
    assert is_square(mat)  # 3 == 3, so True


@pytest.mark.parametrize("dtype", [bool, int, float, complex])
def test_non_square_result_does_not_depend_on_dtype(dtype):
    mat = np.ones((2, 3), dtype=dtype)
    assert not is_square(mat)  # 2 != 3, so False


def test_asymmetric_complex_matrix_is_square():
    mat = np.array([[1 + 2j, 3 - 4j], [5j, -6]])
    assert is_square(mat)  # shape (2, 2): 2 == 2, so True


def test_matrix_containing_nan_is_square():
    mat = np.array([[np.nan, 1.0], [2.0, np.nan]])
    assert is_square(mat)  # shape (2, 2): 2 == 2, so True


def test_element_count_that_is_a_perfect_square_is_not_enough():
    mat = np.zeros((2, 8))
    assert not is_square(mat)  # 2 * 8 = 16 = 4 * 4, but 2 != 8, so False


@pytest.mark.parametrize(
    "shape, expected",
    [
        ((3, 3), True),  # 3 == 3
        ((3, 4), False),  # 3 != 4
    ],
)
def test_returns_boolean(shape, expected):
    result = is_square(np.zeros(shape))
    assert isinstance(result, (bool, np.bool_))
    assert result == expected


def test_input_is_not_modified():
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    original = mat.copy()
    is_square(mat)
    np.testing.assert_array_equal(mat, original)


# NOT SETTLED: A stack of square matrices such as shape (nfreq, n, n) could count as square per matrix or not be a single square matrix; should is_square return True or False for it?
