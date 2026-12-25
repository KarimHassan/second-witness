import numpy as np
import pytest

from skrf.mathFunctions import flatten_c_mat


def _square():
    # s11 = 1+2j, s12 = 3+4j, s21 = 5+6j, s22 = 7+8j
    return np.array([[1 + 2j, 3 + 4j],
                     [5 + 6j, 7 + 8j]])


def test_default_order_is_column_major_interleaved():
    result = flatten_c_mat(_square())
    # F order: s11, s21, s12, s22, each as (re, im) -> 1,2, 5,6, 3,4, 7,8
    expected = np.array([1, 2, 5, 6, 3, 4, 7, 8])
    np.testing.assert_array_equal(result, expected)


def test_explicit_f_order():
    result = flatten_c_mat(_square(), order='F')
    # s11=(1,2), s21=(5,6), s12=(3,4), s22=(7,8)
    expected = np.array([1, 2, 5, 6, 3, 4, 7, 8])
    np.testing.assert_array_equal(result, expected)


def test_c_order():
    result = flatten_c_mat(_square(), order='C')
    # C order: s11=(1,2), s12=(3,4), s21=(5,6), s22=(7,8)
    expected = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("order", ['F', 'C'])
def test_result_is_flat_real_array_of_length_2mn(order):
    result = flatten_c_mat(_square(), order=order)
    assert result.ndim == 1
    assert result.shape == (8,)  # 2 * 2 * 2 = 8
    assert np.isrealobj(result)


def test_non_square_f_order():
    s = np.array([[1 - 1j, 2 - 2j, 3 - 3j],
                  [4 - 4j, 5 - 5j, 6 - 6j]])
    result = flatten_c_mat(s, order='F')
    # columns in turn: (1,4), (2,5), (3,6), each element as (re, -re)
    expected = np.array([1, -1, 4, -4, 2, -2, 5, -5, 3, -3, 6, -6])
    np.testing.assert_array_equal(result, expected)


def test_non_square_c_order():
    s = np.array([[1 - 1j, 2 - 2j, 3 - 3j],
                  [4 - 4j, 5 - 5j, 6 - 6j]])
    result = flatten_c_mat(s, order='C')
    # rows in turn: (1,2,3), (4,5,6), each element as (re, -re)
    expected = np.array([1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("order, expected", [
    # F: s11, s21, s12, s22 as (re, im)
    ('F', [0.5, -0.25, -2.5, 0.0, 0.0, 1.75, 3.0, -4.5]),
    # C: s11, s12, s21, s22 as (re, im)
    ('C', [0.5, -0.25, 0.0, 1.75, -2.5, 0.0, 3.0, -4.5]),
])
def test_fractional_negative_and_pure_parts(order, expected):
    s = np.array([[0.5 - 0.25j, 1.75j],
                  [-2.5 + 0j, 3.0 - 4.5j]])
    result = flatten_c_mat(s, order=order)
    np.testing.assert_array_equal(result, np.array(expected))


@pytest.mark.parametrize("order, expected", [
    # F: s11=(1,2), s21=(5,6), s12=(3,4), s22=(7,8)
    ('F', [1, 2, 5, 6, 3, 4, 7, 8]),
    # C: s11=(1,2), s12=(3,4), s21=(5,6), s22=(7,8)
    ('C', [1, 2, 3, 4, 5, 6, 7, 8]),
])
def test_order_is_independent_of_input_memory_layout(order, expected):
    s = np.asfortranarray(_square())
    result = flatten_c_mat(s, order=order)
    np.testing.assert_array_equal(result, np.array(expected))


# LOOKS WRONG: the example output is "[s11re,s11im,s21re,s12im, ...]", but the fourth entry should be s21im, because each element's real part is followed by its own imaginary part and order='F' places s21 second.
