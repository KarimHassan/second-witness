import numpy as np
import pytest

from skrf.mathFunctions import complex_2_reim


def test_scalar_complex():
    real, imag = complex_2_reim(3 + 4j)
    assert real == 3.0  # real part of 3+4j is 3
    assert imag == 4.0  # imaginary part of 3+4j is 4


def test_scalar_negative_parts():
    real, imag = complex_2_reim(-2.5 - 7.25j)
    assert real == -2.5  # real part of -2.5-7.25j is -2.5
    assert imag == -7.25  # imaginary part is the signed coefficient of j: -7.25


def test_purely_real_input():
    real, imag = complex_2_reim(5.0)
    assert real == 5.0  # 5 = 5 + 0j
    assert imag == 0.0  # 5 = 5 + 0j


def test_purely_imaginary_input():
    real, imag = complex_2_reim(-6j)
    assert real == 0.0  # -6j = 0 - 6j
    assert imag == -6.0  # -6j = 0 - 6j


def test_array_input():
    z = np.array([1 + 2j, -3 + 4j, 5 - 6j])
    real, imag = complex_2_reim(z)
    np.testing.assert_array_equal(real, [1.0, -3.0, 5.0])  # a in each a+bj
    np.testing.assert_array_equal(imag, [2.0, 4.0, -6.0])  # b in each a+bj


def test_list_input():
    real, imag = complex_2_reim([0.5 + 1.5j, 2 - 3j])
    np.testing.assert_array_equal(real, [0.5, 2.0])  # a in each a+bj
    np.testing.assert_array_equal(imag, [1.5, -3.0])  # b in each a+bj


def test_2d_array_preserves_shape():
    z = np.array([[1 + 1j, 2 - 2j], [-3 + 3j, -4 - 4j]])
    real, imag = complex_2_reim(z)
    assert np.shape(real) == (2, 2)  # one real part per element
    assert np.shape(imag) == (2, 2)  # one imaginary part per element
    np.testing.assert_array_equal(real, [[1, 2], [-3, -4]])  # a in each a+bj
    np.testing.assert_array_equal(imag, [[1, -2], [3, -4]])  # b in each a+bj


@pytest.mark.parametrize("z", [1 + 2j, np.array([1 + 2j, 3 - 4j])])
def test_outputs_are_real_valued(z):
    real, imag = complex_2_reim(z)
    assert np.isrealobj(real)  # a real part is a real number
    assert np.isrealobj(imag)  # an imaginary part is a real number (no j)


def test_parts_reconstruct_input():
    z = np.array([0.1 - 0.2j, 1e6 + 1e-6j, -7 + 0j])
    real, imag = complex_2_reim(z)
    np.testing.assert_array_equal(real + 1j * imag, z)  # z = real + j*imag
