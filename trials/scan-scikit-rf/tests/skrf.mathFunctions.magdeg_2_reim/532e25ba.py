import numpy as np
import pytest

from skrf.mathFunctions import magdeg_2_reim

ATOL = 1e-12


@pytest.mark.parametrize(
    "mag, deg, expected",
    [
        # 1*(cos 0 + j sin 0) = 1 + 0j
        (1.0, 0.0, 1 + 0j),
        # 2*(cos 90 + j sin 90) = 2*(0 + 1j) = 0 + 2j
        (2.0, 90.0, 0 + 2j),
        # 3*(cos 180 + j sin 180) = 3*(-1 + 0j) = -3 + 0j
        (3.0, 180.0, -3 + 0j),
        # 4*(cos -90 + j sin -90) = 4*(0 - 1j) = 0 - 4j
        (4.0, -90.0, 0 - 4j),
        # 2*(cos 60 + j sin 60) = 2*(1/2 + j sqrt(3)/2) = 1 + j sqrt(3)
        (2.0, 60.0, 1 + 1j * np.sqrt(3)),
        # sqrt(2)*(cos 45 + j sin 45) = 1 + 1j
        (np.sqrt(2), 45.0, 1 + 1j),
        # 10*(cos 150 + j sin 150) = 10*(-sqrt(3)/2 + j/2) = -5 sqrt(3) + 5j
        (10.0, 150.0, -5 * np.sqrt(3) + 5j),
        # 2*(cos -135 + j sin -135) = -sqrt(2) - j sqrt(2)
        (2.0, -135.0, -np.sqrt(2) - 1j * np.sqrt(2)),
        # 450 deg = 90 deg + 360 deg, so 5*(0 + 1j) = 5j
        (5.0, 450.0, 0 + 5j),
    ],
)
def test_scalar_values(mag, deg, expected):
    result = magdeg_2_reim(mag, deg)
    np.testing.assert_allclose(result, expected, rtol=0, atol=ATOL)


def test_integer_inputs():
    # 7*(cos 90 + j sin 90) = 7j
    result = magdeg_2_reim(7, 90)
    np.testing.assert_allclose(result, 7j, rtol=0, atol=ATOL)


def test_array_inputs():
    mag = np.array([1.0, 2.0, 3.0, 4.0])
    deg = np.array([0.0, 90.0, 180.0, 270.0])
    # 1*1 = 1; 2*j = 2j; 3*(-1) = -3; 4*(-j) = -4j
    expected = np.array([1, 2j, -3, -4j])
    result = magdeg_2_reim(mag, deg)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected, rtol=0, atol=ATOL)


def test_list_inputs():
    # 2*(cos 90 + j sin 90) = 2j; 6*(cos 180 + j sin 180) = -6
    expected = np.array([2j, -6])
    result = magdeg_2_reim([2.0, 6.0], [90.0, 180.0])
    np.testing.assert_allclose(result, expected, rtol=0, atol=ATOL)


def test_two_dimensional_arrays():
    mag = np.array([[1.0, 2.0], [3.0, 4.0]])
    deg = np.array([[90.0, 0.0], [-90.0, 180.0]])
    # 1*j = j; 2*1 = 2; 3*(-j) = -3j; 4*(-1) = -4
    expected = np.array([[1j, 2], [-3j, -4]])
    result = magdeg_2_reim(mag, deg)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=0, atol=ATOL)


def test_result_is_complex():
    result = magdeg_2_reim(np.array([1.0, 2.0]), np.array([0.0, 0.0]))
    assert np.iscomplexobj(result)


def test_inputs_not_modified():
    mag = np.array([1.0, 2.0])
    deg = np.array([30.0, 60.0])
    magdeg_2_reim(mag, deg)
    np.testing.assert_array_equal(mag, [1.0, 2.0])
    np.testing.assert_array_equal(deg, [30.0, 60.0])


# LOOKS WRONG: `mag` is documented as "A complex number or sequence of real numbers", I would expect "A real number or sequence of real numbers", because a linear magnitude is real.
# LOOKS WRONG: `deg` is documented as "A complex number or sequence of real numbers", I would expect "A real number or sequence of real numbers", because a phase in degrees is real.
