import numpy as np
import pytest

from filterpy.common.helpers import pretty_str


def test_documented_matrix_example():
    arr = np.array([[4., .1], [.1, 5]])
    # len("cov = ") = 6, plus NumPy's 1 leading space = 7 spaces on row two
    expected = "cov = [[4.  0.1]\n       [0.1 5. ]]"
    assert pretty_str('cov', arr) == expected


def test_documented_column_vector_example():
    arr = np.array([[1], [2], [3]])
    # 3x1 column -> transpose is [[1 2 3]], marked with .T
    assert pretty_str('x', arr) == "x = [[1 2 3]].T"


def test_float_column_vector():
    arr = np.array([[1.5], [2.5], [3.5]])
    # transpose of the 3x1 column is [[1.5 2.5 3.5]]
    assert pretty_str('x', arr) == "x = [[1.5 2.5 3.5]].T"


def test_row_vector_is_not_transposed():
    arr = np.array([[1, 2, 3]])
    # already one line, so "x = " + str(arr)
    assert pretty_str('x', arr) == "x = [[1 2 3]]"


def test_one_dimensional_array():
    arr = np.array([1, 2, 3])
    # not a column vector, so "x = " + str(arr)
    assert pretty_str('x', arr) == "x = [1 2 3]"


def test_continuation_indent_follows_label_length():
    arr = np.array([[1, 2], [3, 4]])
    # len("covariance = ") = 13, plus NumPy's 1 leading space = 14 spaces
    expected = "covariance = [[1 2]\n" + " " * 14 + "[3 4]]"
    assert pretty_str('covariance', arr) == expected


@pytest.mark.parametrize("value, expected", [
    (3, "x = 3"),                # "x = " + str(3)
    (2.5, "x = 2.5"),            # "x = " + str(2.5)
    (1e-12, "x = 1e-12"),        # "x = " + str(1e-12)
    (2.5e20, "x = 2.5e+20"),     # "x = " + str(2.5e20)
])
def test_scalar(value, expected):
    assert pretty_str('x', value) == expected


def test_list_uses_str():
    # "x = " + str([1, 2, 3])
    assert pretty_str('x', [1, 2, 3]) == "x = [1, 2, 3]"


def test_very_small_column_vector():
    arr = np.array([[1e-12], [2e-12]])
    # transpose: [1e-12, 2e-12], printed by NumPy in exponent form
    assert pretty_str('x', arr) == "x = [[1.e-12 2.e-12]].T"


def test_very_large_column_vector():
    arr = np.array([[1e12], [2e12]])
    # transpose: [1e12, 2e12], printed by NumPy in exponent form
    assert pretty_str('x', arr) == "x = [[1.e+12 2.e+12]].T"


def test_very_small_matrix():
    arr = np.array([[4e-12, 1e-12], [1e-12, 5e-12]])
    # len("P = ") = 4, plus NumPy's 1 leading space = 5 spaces
    expected = "P = [[4.e-12 1.e-12]\n     [1.e-12 5.e-12]]"
    assert pretty_str('P', arr) == expected


def test_very_large_matrix():
    arr = np.array([[4e12, 1e12], [1e12, 5e12]])
    # len("P = ") = 4, plus NumPy's 1 leading space = 5 spaces
    expected = "P = [[4.e+12 1.e+12]\n     [1.e+12 5.e+12]]"
    assert pretty_str('P', arr) == expected


def test_second_call_reflects_mutated_array():
    arr = np.array([[1], [2], [3]])
    assert pretty_str('x', arr) == "x = [[1 2 3]].T"
    arr[1, 0] = 20
    # entries are now 1, 20, 3, each padded to width 2
    assert pretty_str('x', arr) == "x = [[ 1 20  3]].T"


def test_second_call_reflects_new_label():
    arr = np.array([[1, 2], [3, 4]])
    assert pretty_str('a', arr) == "a = [[1 2]\n     [3 4]]"
    # len("abc = ") = 6, plus NumPy's 1 leading space = 7 spaces
    assert pretty_str('abc', arr) == "abc = [[1 2]\n       [3 4]]"


def test_input_array_is_not_modified():
    arr = np.array([[1], [2], [3]])
    pretty_str('x', arr)
    assert arr.shape == (3, 1)
    np.testing.assert_array_equal(arr, np.array([[1], [2], [3]]))


# LOOKS WRONG: the first example under pretty_str calls pprint, I would expect print(pretty_str(...)), since the documented function returns a string.
# LOOKS WRONG: "Optionally transposes column vectors", but the signature has no option for it, so I would expect the text to say column vectors are always transposed or to name the option.
# LOOKS WRONG: "arr can be any time convertible by str(arr)", I would expect "any type", since it refers to the kind of object.

# NOT SETTLED: a column vector too long for NumPy's line width may wrap; should it still be forced onto one line, and if not, how should the wrapped lines and ".T" be laid out?
