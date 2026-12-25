import numpy as np
import pytest

from skrf.mathFunctions import dirac_delta


def test_zero_int_returns_one():
    assert dirac_delta(0) == 1  # x = 0, so delta = 1


def test_zero_float_returns_one():
    assert dirac_delta(0.0) == 1  # x = 0.0, so delta = 1


def test_negative_zero_returns_one():
    assert dirac_delta(-0.0) == 1  # -0.0 equals 0, so delta = 1


@pytest.mark.parametrize("x", [1, -1, 2, 0.5, -0.5, 1e6, -1e6])
def test_nonzero_scalar_returns_zero(x):
    assert dirac_delta(x) == 0  # x != 0, so delta = 0


@pytest.mark.parametrize("x", [1e-3, -1e-3, 1e-12, -1e-12, 1e-300, -1e-300])
def test_small_nonzero_scalar_returns_zero(x):
    assert dirac_delta(x) == 0  # x != 0 however small, so delta = 0


def test_array_is_evaluated_elementwise():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    expected = np.array([0, 0, 1, 0, 0])  # only index 2 has x = 0
    result = dirac_delta(x)
    assert np.shape(result) == (5,)
    np.testing.assert_array_equal(result, expected)


def test_integer_array():
    x = np.array([0, 3, 0, -3])
    expected = np.array([1, 0, 1, 0])  # indices 0 and 2 have x = 0
    np.testing.assert_array_equal(dirac_delta(x), expected)


def test_list_input():
    result = dirac_delta([0, 1, 0])
    expected = np.array([1, 0, 1])  # first and last elements are 0
    np.testing.assert_array_equal(result, expected)


def test_two_dimensional_array_keeps_shape():
    x = np.array([[0.0, 1.0], [-1.0, 0.0]])
    expected = np.array([[1, 0], [0, 1]])  # zeros lie on the diagonal
    result = dirac_delta(x)
    assert np.shape(result) == (2, 2)
    np.testing.assert_array_equal(result, expected)


def test_input_array_is_not_modified():
    x = np.array([0.0, 4.0])
    dirac_delta(x)
    np.testing.assert_array_equal(x, np.array([0.0, 4.0]))  # same values as before the call


# LOOKS WRONG: the Dirac delta is stated to equal 1 at x=0 (citing Wikipedia's Dirac delta), but I would expect a distribution that is zero away from 0 with unit integral and no finite value at 0; the stated 1/0 definition is the Kronecker delta (or an indicator of zero), so the name or reference appears wrong.
