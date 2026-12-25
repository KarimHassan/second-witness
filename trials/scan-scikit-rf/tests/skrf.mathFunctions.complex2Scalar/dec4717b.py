import numpy as np
import pytest

from skrf.mathFunctions import complex2Scalar


def check(z, expected):
    result = np.asarray(complex2Scalar(z))
    expected = np.asarray(expected, dtype=float)
    assert result.shape == expected.shape
    assert not np.iscomplexobj(result)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)


def test_single_complex_number():
    # 3+4j -> real 3, imag 4
    check(3 + 4j, [3, 4])


def test_single_complex_number_negative_parts():
    # -1.5-2.5j -> real -1.5, imag -2.5
    check(-1.5 - 2.5j, [-1.5, -2.5])


def test_numpy_complex_scalar():
    # 2-7j -> real 2, imag -7
    check(np.complex128(2 - 7j), [2, -7])


def test_purely_imaginary_number():
    # 0+5j -> real 0, imag 5
    check(5j, [0, 5])


def test_real_number_has_zero_imaginary_part():
    # 6.0 = 6+0j -> real 6, imag 0
    check(6.0, [6, 0])


def test_list_is_interleaved_in_order():
    # z[0]=1+2j -> 1, 2; z[1]=3+4j -> 3, 4; z[2]=5+6j -> 5, 6
    check([1 + 2j, 3 + 4j, 5 + 6j], [1, 2, 3, 4, 5, 6])


def test_array_is_interleaved_in_order():
    # z[0]=-1+0.5j -> -1, 0.5; z[1]=2-3j -> 2, -3
    check(np.array([-1 + 0.5j, 2 - 3j]), [-1, 0.5, 2, -3])


def test_tuple_input():
    # z[0]=9-8j -> 9, -8; z[1]=-7+6j -> -7, 6
    check((9 - 8j, -7 + 6j), [9, -8, -7, 6])


def test_one_element_list():
    # z[0]=4-1j -> 4, -1
    check([4 - 1j], [4, -1])


def test_real_array_has_zero_imaginary_parts():
    # 1 -> 1, 0; -2 -> -2, 0; 3 -> 3, 0
    check(np.array([1.0, -2.0, 3.0]), [1, 0, -2, 0, 3, 0])


def test_mixed_real_and_complex_list():
    # 1 -> 1, 0; 2j -> 0, 2; 3+4j -> 3, 4
    check([1, 2j, 3 + 4j], [1, 0, 0, 2, 3, 4])


def test_long_array_positions():
    n = np.arange(50)
    z = n + 1j * (n + 100)
    # z[k] = k + (k+100)j, so output[2k] = k and output[2k+1] = k+100
    expected = [value for k in range(50) for value in (k, k + 100)]
    check(z, expected)


@pytest.mark.parametrize(
    "z, expected",
    [
        # real 1e-12, imag -1e-15
        (1e-12 - 1e-15j, [1e-12, -1e-15]),
        # real 1e12, imag 2e15
        (1e12 + 2e15j, [1e12, 2e15]),
    ],
)
def test_extreme_magnitudes(z, expected):
    check(z, expected)


# NOT SETTLED: the documented order is given only for one-dimensional input; for a multidimensional array, should the output be flattened (and in which element order) or keep some of the input's shape?
