import numpy as np
import pytest

from skrf.mathFunctions import find_correct_sign


def test_real_approx_positive_selects_positive_z1():
    z1 = np.array([2.0])
    z2 = np.array([-2.0])
    z_approx = np.array([1.9])
    # sign(z1)=+1 equals sign(z_approx)=+1, so take z1 = 2
    np.testing.assert_allclose(find_correct_sign(z1, z2, z_approx), [2.0])


def test_real_approx_negative_selects_negative_z2():
    z1 = np.array([2.0])
    z2 = np.array([-2.0])
    z_approx = np.array([-2.1])
    # sign(z1)=+1 differs from sign(z_approx)=-1, so take z2 = -2
    np.testing.assert_allclose(find_correct_sign(z1, z2, z_approx), [-2.0])


def test_real_approx_negative_selects_negative_z1():
    z1 = np.array([-3.0])
    z2 = np.array([3.0])
    z_approx = np.array([-2.5])
    # sign(z1)=-1 equals sign(z_approx)=-1, so take z1 = -3
    np.testing.assert_allclose(find_correct_sign(z1, z2, z_approx), [-3.0])


def test_real_choice_is_elementwise():
    z1 = np.array([1.0, 2.0, -3.0, -4.0])
    z2 = np.array([-1.0, -2.0, 3.0, 4.0])
    z_approx = np.array([0.8, -2.2, 2.7, -4.1])
    # signs of z1:       +, +, -, -
    # signs of z_approx: +, -, +, -
    # choose:           z1, z2, z2, z1 = 1, -2, 3, -4
    result = find_correct_sign(z1, z2, z_approx)
    np.testing.assert_allclose(result, [1.0, -2.0, 3.0, -4.0])


def test_no_sign_match_on_z1_falls_back_to_z2():
    z1 = np.array([3.0])
    z2 = np.array([5.0])
    z_approx = np.array([-1.0])
    # sign(z1)=+1 differs from sign(z_approx)=-1, so the "else" branch gives z2 = 5
    np.testing.assert_allclose(find_correct_sign(z1, z2, z_approx), [5.0])


def test_complex_approx_with_same_phase_as_z1():
    z1 = np.array([1 + 1j, -1 + 1j])
    z2 = -z1
    z_approx = 2 * z1
    # z_approx is a positive multiple of z1, so the signs match: take z1
    result = find_correct_sign(z1, z2, z_approx)
    np.testing.assert_allclose(result, [1 + 1j, -1 + 1j])


def test_complex_approx_with_same_phase_as_z2():
    z1 = np.array([1 + 1j, -1 + 1j])
    z2 = -z1
    z_approx = 2 * z2
    # z_approx is opposite in phase to z1, so the signs differ: take z2
    result = find_correct_sign(z1, z2, z_approx)
    np.testing.assert_allclose(result, [-1 - 1j, 1 - 1j])


def test_complex_choice_is_elementwise():
    z1 = np.array([2 + 2j, 3 + 3j])
    z2 = np.array([-2 - 2j, -3 - 3j])
    z_approx = np.array([1 + 1j, -1 - 1j])
    # element 0 has the phase of z1: 2+2j; element 1 has the phase of z2: -3-3j
    result = find_correct_sign(z1, z2, z_approx)
    np.testing.assert_allclose(result, [2 + 2j, -3 - 3j])


def test_two_dimensional_input_keeps_shape():
    z1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    z2 = -z1
    z_approx = np.array([[1.0, -1.0], [-1.0, 1.0]])
    # matching signs keep z1; mismatches take z2: [[1, -2], [-3, 4]]
    result = find_correct_sign(z1, z2, z_approx)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, [[1.0, -2.0], [-3.0, 4.0]])


def test_returns_numpy_array():
    result = find_correct_sign(np.array([2.0]), np.array([-2.0]), np.array([1.0]))
    # the documented return type is np.array
    assert isinstance(result, np.ndarray)


# NOT SETTLED: the meaning of sign() for complex values when z_approx only approximates a root is not defined (real part, imaginary part, phase or NumPy's version-dependent np.sign); which comparison should decide the match?
