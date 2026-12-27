import numpy as np
import pytest

from filterpy.common.helpers import pretty_str


def _numbers(text, label):
    prefix = label + " = "
    assert text.startswith(prefix)
    body = text[len(prefix):]
    if body.endswith(".T"):
        body = body[:-2]
    return np.array([float(t) for t in body.replace("[", " ").replace("]", " ").split()])


def test_documented_matrix_example():
    got = pretty_str('cov', np.array([[4., .1], [.1, 5]]))
    # len("cov = ") = 6 spaces of padding, plus NumPy's own 1 space = 7
    assert got == "cov = [[4.  0.1]\n       [0.1 5. ]]"


def test_documented_column_vector_example():
    got = pretty_str('x', np.array([[1], [2], [3]]))
    # 3x1 column is drawn as its 1x3 transpose followed by .T
    assert got == "x = [[1 2 3]].T"


def test_float_column_vector_is_transposed():
    got = pretty_str('vel', np.array([[1.5], [2.5]]))
    # transpose of [[1.5], [2.5]] is [[1.5, 2.5]]
    assert got == "vel = [[1.5 2.5]].T"


def test_row_vector_is_not_transposed():
    got = pretty_str('x', np.array([[1, 2, 3]]))
    # already on one line: "x = " + str(arr)
    assert got == "x = [[1 2 3]]"


def test_one_dimensional_array():
    got = pretty_str('z', np.array([1, 2, 3]))
    # "z = " + "[1 2 3]"
    assert got == "z = [1 2 3]"


def test_continuation_lines_align_with_longer_label():
    got = pretty_str('matrix', np.array([[1, 2], [3, 4], [5, 6]]))
    # len("matrix = ") = 9 spaces of padding, plus NumPy's own 1 space = 10
    assert got == "matrix = [[1 2]\n          [3 4]\n          [5 6]]"


def test_integer_scalar():
    got = pretty_str('n', 7)
    # "n = " + str(7)
    assert got == "n = 7"


def test_float_scalar():
    got = pretty_str('dt', 0.5)
    # "dt = " + str(0.5)
    assert got == "dt = 0.5"


def test_very_small_matrix_keeps_values():
    arr = np.array([[4., .1], [.1, 5.]]) * 1e-12
    got = pretty_str('cov', arr)
    # [4, 0.1, 0.1, 5] * 1e-12
    np.testing.assert_allclose(_numbers(got, 'cov'),
                               [4e-12, 1e-13, 1e-13, 5e-12], rtol=1e-6)


def test_very_large_matrix_keeps_values():
    arr = np.array([[4., .1], [.1, 5.]]) * 1e12
    got = pretty_str('cov', arr)
    # [4, 0.1, 0.1, 5] * 1e12
    np.testing.assert_allclose(_numbers(got, 'cov'),
                               [4e12, 1e11, 1e11, 5e12], rtol=1e-6)


def test_very_small_column_vector_keeps_values():
    got = pretty_str('x', np.array([[1.], [2.], [3.]]) * 1e-12)
    assert got.endswith(".T")
    # [1, 2, 3] * 1e-12
    np.testing.assert_allclose(_numbers(got, 'x'),
                               [1e-12, 2e-12, 3e-12], rtol=1e-6)


def test_very_large_column_vector_keeps_values():
    got = pretty_str('x', np.array([[1.], [2.], [3.]]) * 1e12)
    assert got.endswith(".T")
    # [1, 2, 3] * 1e12
    np.testing.assert_allclose(_numbers(got, 'x'),
                               [1e12, 2e12, 3e12], rtol=1e-6)


def test_second_call_reflects_changed_array():
    arr = np.array([[1], [2], [3]])
    assert pretty_str('x', arr) == "x = [[1 2 3]].T"
    arr[1, 0] = 9
    # middle element changed from 2 to 9
    assert pretty_str('x', arr) == "x = [[1 9 3]].T"


def test_second_call_reflects_changed_label():
    arr = np.array([[1, 2], [3, 4]])
    assert pretty_str('a', arr) == "a = [[1 2]\n     [3 4]]"
    # len("abc = ") = 6, plus NumPy's 1 space = 7
    assert pretty_str('abc', arr) == "abc = [[1 2]\n       [3 4]]"


def test_input_array_is_not_modified():
    arr = np.array([[1], [2], [3]])
    pretty_str('x', arr)
    # printing must leave the 3x1 shape and values unchanged
    np.testing.assert_array_equal(arr, np.array([[1], [2], [3]]))


# LOOKS WRONG: the first example calls `pprint('cov', ...)`, I would expect `print(pretty_str('cov', ...))`, because the function documented is `pretty_str`, which generates a string.
# LOOKS WRONG: the text says it "Optionally transposes column vectors", I would expect either a parameter controlling this or "Transposes", because the signature has only `label` and `arr`.
# LOOKS WRONG: the text says "any time convertible by `str(arr)`", I would expect "any type", because it refers to the type of the input.

# NOT SETTLED: a 1x1 array is both a column and a row vector; should it be printed with `.T` or without?
