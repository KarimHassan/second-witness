import numpy as np
import pytest

from filterpy.common.helpers import pretty_str


@pytest.fixture(autouse=True)
def default_print_options():
    with np.printoptions(edgeitems=3, threshold=1000, linewidth=75,
                         precision=8, suppress=False):
        yield


def test_documented_matrix_example():
    # "cov = " is 6 characters; NumPy's second row already starts with 1 space,
    # so the second line has 6 + 1 = 7 leading spaces
    expected = "cov = [[4.  0.1]\n       [0.1 5. ]]"
    assert pretty_str('cov', np.array([[4., .1], [.1, 5]])) == expected


def test_documented_column_vector_example():
    # shape (3, 1) is transposed to (1, 3) and marked with .T
    expected = "x = [[1 2 3]].T"
    assert pretty_str('x', np.array([[1], [2], [3]])) == expected


def test_float_column_vector_is_drawn_on_one_line():
    # transpose of [[1.5], [2.5]] is [[1.5 2.5]], followed by .T
    expected = "v = [[1.5 2.5]].T"
    assert pretty_str('v', np.array([[1.5], [2.5]])) == expected


def test_row_vector_is_not_marked_as_transposed():
    # shape (1, 3) is not a column vector, so there is no .T
    expected = "x = [[1 2 3]]"
    assert pretty_str('x', np.array([[1, 2, 3]])) == expected


def test_one_dimensional_array():
    # label + " = " + str(arr)
    expected = "x = [1 2 3]"
    assert pretty_str('x', np.array([1, 2, 3])) == expected


def test_integer_scalar():
    # label + " = " + str(3)
    assert pretty_str('n', 3) == "n = 3"


def test_float_scalar():
    # label + " = " + str(2.5)
    assert pretty_str('dt', 2.5) == "dt = 2.5"


def test_longer_label_aligns_continuation_lines():
    # len("sigma = ") = 8, plus NumPy's own 1 space = 9 leading spaces
    expected = "sigma = [[1 2]\n         [3 4]]"
    assert pretty_str('sigma', np.array([[1, 2], [3, 4]])) == expected


def test_three_rows_all_aligned():
    # len("A = ") = 4, plus NumPy's own 1 space = 5 leading spaces on each row
    expected = "A = [[1 2]\n     [3 4]\n     [5 6]]"
    assert pretty_str('A', np.array([[1, 2], [3, 4], [5, 6]])) == expected


def test_returns_a_string():
    assert isinstance(pretty_str('x', np.array([1, 2])), str)

# LOOKS WRONG: the first example calls pprint('cov', ...) in the documentation of pretty_str, I would expect print(pretty_str('cov', ...)), because the example should exercise the documented function.
# LOOKS WRONG: column vectors are "optionally" transposed, I would expect either a parameter controlling this or no "optionally", because the signature (label, arr) offers no option.
