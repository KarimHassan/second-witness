import numpy as np
import pytest

from filterpy.common.helpers import pretty_str


def test_matrix_documented_example():
    # "cov = " is 6 characters; numpy's own 1-space indent makes 6 + 1 = 7
    expected = "cov = [[4.  0.1]\n       [0.1 5. ]]"
    assert pretty_str('cov', np.array([[4., .1], [.1, 5]])) == expected


def test_column_vector_documented_example():
    # column [[1], [2], [3]] is drawn as its transpose [[1 2 3]] plus ".T"
    expected = "x = [[1 2 3]].T"
    assert pretty_str('x', np.array([[1], [2], [3]])) == expected


def test_float_column_vector_is_transposed():
    # column [[1.5], [2.5]] -> row [[1.5 2.5]] plus ".T"
    expected = "v = [[1.5 2.5]].T"
    assert pretty_str('v', np.array([[1.5], [2.5]])) == expected


@pytest.mark.parametrize("label", ["I", "abcdef"])
def test_continuation_lines_align_with_label(label):
    # prefix is len(label) + 3 (" = "); numpy adds 1 space to later rows
    # "I": 1 + 3 + 1 = 5 spaces; "abcdef": 6 + 3 + 1 = 10 spaces
    pad = " " * (len(label) + 4)
    expected = (label + " = [[1 0 0]\n"
                + pad + "[0 1 0]\n"
                + pad + "[0 0 1]]")
    assert pretty_str(label, np.eye(3, dtype=int)) == expected


def test_one_dimensional_array_is_not_transposed():
    # str(np.array([1, 2, 3])) = "[1 2 3]"; it is not a column vector
    expected = "x = [1 2 3]"
    assert pretty_str('x', np.array([1, 2, 3])) == expected


def test_row_vector_is_not_transposed():
    # shape (1, 3) is already on one line, so no ".T"
    expected = "x = [[1 2 3]]"
    assert pretty_str('x', np.array([[1, 2, 3]])) == expected


@pytest.mark.parametrize("value, expected", [
    (3, "x = 3"),        # "x" + " = " + str(3)
    (2.5, "x = 2.5"),    # "x" + " = " + str(2.5)
    (-7, "x = -7"),      # "x" + " = " + str(-7)
])
def test_scalar_is_assigned_using_str(value, expected):
    assert pretty_str('x', value) == expected


# LOOKS WRONG: the first example calls `pprint('cov', ...)`, but I would expect `print(pretty_str('cov', ...))`, because this function is `pretty_str` and the second example uses it that way.
# LOOKS WRONG: the text says it "Optionally transposes column vectors", but I would expect either an option or "always", because the signature `(label, arr)` has no way to choose.
# LOOKS WRONG: "any time convertible by `str(arr)`" is stated, but I would expect "any type", because it appears to be a typo.

# NOT SETTLED: a long column vector may exceed NumPy's line width; should its transposed form wrap (and how should later lines be indented) or stay on one line?
