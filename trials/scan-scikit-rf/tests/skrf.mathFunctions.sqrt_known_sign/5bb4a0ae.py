import numpy as np
import pytest

from skrf.mathFunctions import sqrt_known_sign


@pytest.mark.parametrize(
    "z_squared, z_approx, expected",
    [
        # (3+4j)^2 = 9 - 16 + 24j = -7+24j; approx is near +(3+4j)
        (-7 + 24j, 2.9 + 4.1j, 3 + 4j),
        # same square; approx is near -(3+4j) = -3-4j
        (-7 + 24j, -2.9 - 4.1j, -3 - 4j),
        # (2-3j)^2 = 4 - 9 - 12j = -5-12j; approx is near 2-3j
        (-5 - 12j, 2.2 - 2.8j, 2 - 3j),
        # same square; approx is near -(2-3j) = -2+3j
        (-5 - 12j, -2.2 + 2.8j, -2 + 3j),
        # (1+1j)^2 = 1 - 1 + 2j = 2j; approx is near 1+1j
        (0 + 2j, 0.9 + 1.2j, 1 + 1j),
        # same square; approx is near -1-1j
        (0 + 2j, -0.9 - 1.2j, -1 - 1j),
        # 2^2 = 4; approx is near +2
        (4 + 0j, 1.9 + 0j, 2 + 0j),
        # (-2)^2 = 4; approx is near -2
        (4 + 0j, -1.9 + 0j, -2 + 0j),
        # (2j)^2 = -4; approx is near +2j
        (-4 + 0j, 0.1 + 1.9j, 0 + 2j),
        # (-2j)^2 = -4; approx is near -2j
        (-4 + 0j, 0.1 - 1.9j, 0 - 2j),
    ],
)
def test_scalar_root_matches_approximation(z_squared, z_approx, expected):
    result = sqrt_known_sign(z_squared, z_approx)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "z_approx, expected",
    [
        # (2j)^2 = -4; approx selects +2j
        (2j, 2j),
        # (-2j)^2 = -4; approx selects -2j
        (-2j, -2j),
    ],
)
def test_negative_zero_imaginary_part_still_follows_approximation(z_approx, expected):
    result = sqrt_known_sign(complex(-4.0, -0.0), z_approx)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "z_approx, expected",
    [
        # (-1+0.01j)^2 = 1 - 0.0001 - 0.02j = 0.9999-0.02j; approx is on this root
        (-1 + 0.01j, -1 + 0.01j),
        # the other root is -(-1+0.01j) = 1-0.01j
        (1 - 0.01j, 1 - 0.01j),
    ],
)
def test_exact_approximation_is_recovered(z_approx, expected):
    result = sqrt_known_sign(0.9999 - 0.02j, z_approx)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_array_sign_is_chosen_per_element():
    # (3+4j)^2   = -7+24j
    # (-3-4j)^2  = -7+24j
    # (1-2j)^2   = 1 - 4 - 4j = -3-4j
    # (-2+5j)^2  = 4 - 25 - 20j = -21-20j
    z_squared = np.array([-7 + 24j, -7 + 24j, -3 - 4j, -21 - 20j])
    z_approx = np.array([3.1 + 3.9j, -3.1 - 3.9j, 1.1 - 1.9j, -1.9 + 5.1j])
    expected = np.array([3 + 4j, -3 - 4j, 1 - 2j, -2 + 5j])

    result = sqrt_known_sign(z_squared, z_approx)

    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_two_dimensional_array_keeps_shape():
    # (1+2j)^2 = -3+4j, (2+1j)^2 = 3+4j
    # (3-1j)^2 = 8-6j,  (1-3j)^2 = -8-6j
    z_squared = np.array([[-3 + 4j, 3 + 4j], [8 - 6j, -8 - 6j]])
    expected = np.array([[1 + 2j, -2 - 1j], [-3 + 1j, 1 - 3j]])
    z_approx = expected + (0.1 - 0.1j)

    result = sqrt_known_sign(z_squared, z_approx)

    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_complex_scalar_returns_complex_scalar():
    # (3+4j)^2 = -7+24j
    result = sqrt_known_sign(-7 + 24j, 3 + 4j)

    assert np.isscalar(result)
    assert isinstance(result, complex)


def test_complex_array_returns_complex_array_of_same_type():
    # (1+1j)^2 = 2j, (3+4j)^2 = -7+24j
    z_squared = np.array([2j, -7 + 24j], dtype=np.complex128)
    z_approx = np.array([1 + 1j, 3 + 4j], dtype=np.complex128)

    result = sqrt_known_sign(z_squared, z_approx)

    assert isinstance(result, np.ndarray)
    assert result.dtype == z_squared.dtype


def test_inputs_are_not_modified():
    # (3+4j)^2 = -7+24j, (1-2j)^2 = -3-4j
    z_squared = np.array([-7 + 24j, -3 - 4j])
    z_approx = np.array([-3 - 4j, 1 - 2j])

    sqrt_known_sign(z_squared, z_approx)

    np.testing.assert_array_equal(z_squared, np.array([-7 + 24j, -3 - 4j]))
    np.testing.assert_array_equal(z_approx, np.array([-3 - 4j, 1 - 2j]))


# NOT SETTLED: the meaning of "sign chosen to match" for a complex number when z_approx is far in phase from both roots, so that real-part sign, imaginary-part sign and nearness can seem to disagree; should the root nearest in distance or phase be chosen, or should the sign of a particular component be matched?
