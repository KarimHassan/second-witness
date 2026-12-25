import numpy as np
import pytest

from skrf.mathFunctions import complex2Scalar, scalar2Complex


def check(result, expected):
    result = np.atleast_1d(result)
    expected = np.asarray(expected, dtype=complex)
    assert result.shape == expected.shape
    assert np.iscomplexobj(result)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)


def test_two_pairs_from_list():
    # z0 = 1 + 2j, z1 = 3 + 4j
    check(scalar2Complex([1, 2, 3, 4]), [1 + 2j, 3 + 4j])


def test_single_pair():
    # z0 = 5 + 7j
    check(scalar2Complex([5, 7]), [5 + 7j])


def test_ndarray_with_signs_and_fractions():
    s = np.array([-1.5, 2.25, 0.5, -4.0, -3.0, -0.125])
    # z0 = -1.5 + 2.25j, z1 = 0.5 - 4j, z2 = -3 - 0.125j
    check(scalar2Complex(s), [-1.5 + 2.25j, 0.5 - 4j, -3 - 0.125j])


def test_tuple_input():
    # z0 = 8 - 9j, z1 = -10 + 11j
    check(scalar2Complex((8, -9, -10, 11)), [8 - 9j, -10 + 11j])


def test_purely_real_and_purely_imaginary():
    # z0 = 6 + 0j = 6, z1 = 0 + 3j = 3j
    check(scalar2Complex([6, 0, 0, 3]), [6 + 0j, 3j])


def test_long_input_preserves_order():
    s = np.arange(100, dtype=float)
    # z[k] = s[2k] + j*s[2k+1] = 2k + j(2k+1), for k = 0..49
    expected = [2 * k + 1j * (2 * k + 1) for k in range(50)]
    check(scalar2Complex(s), expected)


@pytest.mark.parametrize("scale", [1e-15, 1e15])
def test_extreme_magnitudes(scale):
    s = [1 * scale, -2 * scale, 3 * scale, 4 * scale]
    # z0 = (1 - 2j)*scale, z1 = (3 + 4j)*scale
    check(scalar2Complex(s), [(1 - 2j) * scale, (3 + 4j) * scale])


def test_inverts_complex2scalar():
    z = np.array([1 - 1j, 2.5 + 3.5j, -4 + 0j])
    # inverse relationship: the result must be z itself
    check(scalar2Complex(complex2Scalar(z)), z)


def test_complex2scalar_inverts_result():
    s = np.array([1.0, 2.0, -3.0, 4.0, 5.0, -6.0])
    # inverse relationship: serializing again gives back s
    result = complex2Scalar(scalar2Complex(s))
    np.testing.assert_allclose(np.ravel(result), s, rtol=1e-12, atol=0)


# NOT SETTLED: the layout for multidimensional input is not stated; should an (N, 2M) array be flattened, or paired along a particular axis with the other axes preserved?
