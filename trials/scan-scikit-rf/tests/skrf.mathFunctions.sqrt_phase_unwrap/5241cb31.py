import numpy as np
import pytest

from skrf.mathFunctions import sqrt_phase_unwrap

# The expected values use sqrt(|z|) * exp(1j * unwrap(arg(z)) / 2), with arg in
# radians. The 1j is required for the result to be a square root of z.


def polar(magnitude, angle):
    return np.asarray(magnitude) * np.exp(1j * np.asarray(angle))


def test_scalar_positive_real():
    # |9| = 9, arg = 0, so sqrt(9) * exp(0) = 3
    assert sqrt_phase_unwrap(9 + 0j) == pytest.approx(3 + 0j)


def test_scalar_positive_imaginary():
    # |4j| = 4, arg = pi/2, so 2 * exp(1j*pi/4) = sqrt(2) + 1j*sqrt(2)
    expected = np.sqrt(2) + 1j * np.sqrt(2)
    assert sqrt_phase_unwrap(4j) == pytest.approx(expected)


def test_scalar_second_quadrant():
    # z = -2 + 2j*sqrt(3): |z| = 4, arg = 2*pi/3
    # 2 * exp(1j*pi/3) = 1 + 1j*sqrt(3)
    result = sqrt_phase_unwrap(-2 + 2j * np.sqrt(3))
    assert result == pytest.approx(1 + 1j * np.sqrt(3))


def test_scalar_third_quadrant():
    # z = -2 - 2j*sqrt(3): |z| = 4, arg = -2*pi/3
    # 2 * exp(-1j*pi/3) = 1 - 1j*sqrt(3)
    result = sqrt_phase_unwrap(-2 - 2j * np.sqrt(3))
    assert result == pytest.approx(1 - 1j * np.sqrt(3))


def test_phase_unwraps_counterclockwise_across_branch_cut():
    # unwrapped arg = 0, 3pi/4, 3pi/2, 9pi/4 (principal: 0, 3pi/4, -pi/2, pi/4)
    z = polar(4, [0, 3 * np.pi / 4, 3 * np.pi / 2, 9 * np.pi / 4])
    # sqrt(4) = 2, half angles = 0, 3pi/8, 3pi/4, 9pi/8
    expected = polar(2, [0, 3 * np.pi / 8, 3 * np.pi / 4, 9 * np.pi / 8])
    np.testing.assert_allclose(sqrt_phase_unwrap(z), expected, atol=1e-12)


def test_phase_unwraps_clockwise_across_branch_cut():
    # unwrapped arg = 0, -3pi/4, -3pi/2, -9pi/4
    z = polar(9, [0, -3 * np.pi / 4, -3 * np.pi / 2, -9 * np.pi / 4])
    # sqrt(9) = 3, half angles = 0, -3pi/8, -3pi/4, -9pi/8
    expected = polar(3, [0, -3 * np.pi / 8, -3 * np.pi / 4, -9 * np.pi / 8])
    np.testing.assert_allclose(sqrt_phase_unwrap(z), expected, atol=1e-12)


def test_varying_magnitude_with_unwrapped_phase():
    # |z| = 1, 4, 9, 16 and unwrapped arg = pi/2, pi, 3pi/2, 2pi
    # arg = pi is approached from below the next sample, continuing upward
    z = polar([1, 4, 9, 16], [np.pi / 2, 0.9 * np.pi, 3 * np.pi / 2, 2 * np.pi])
    # sqrt|z| = 1, 2, 3, 4 and half angles = pi/4, 0.45pi, 3pi/4, pi
    expected = polar([1, 2, 3, 4], [np.pi / 4, 0.45 * np.pi, 3 * np.pi / 4, np.pi])
    np.testing.assert_allclose(sqrt_phase_unwrap(z), expected, atol=1e-12)


def test_multiple_turns_remain_continuous():
    # arg runs from 0 to 6pi in steps of 6pi/30 = 0.2pi (less than pi)
    theta = np.linspace(0, 6 * np.pi, 31)
    z = polar(25, theta)
    # sqrt(25) = 5, half angle runs from 0 to 3pi
    expected = polar(5, theta / 2)
    np.testing.assert_allclose(sqrt_phase_unwrap(z), expected, atol=1e-12)


def test_square_of_result_recovers_input():
    z = np.array([1 + 2j, -3 + 1j, -2 - 5j, 4 - 1j, 0.5 + 0.5j])
    # (sqrt(|z|) * exp(1j*arg/2))**2 = |z| * exp(1j*arg) = z
    np.testing.assert_allclose(sqrt_phase_unwrap(z) ** 2, z, atol=1e-12)


def test_list_input():
    # sqrt(1) = 1; 4j gives 2*exp(1j*pi/4); -9+0.0j has arg pi, giving 3j
    result = sqrt_phase_unwrap([1 + 0j, 4j, -9 + 0j])
    expected = [1, np.sqrt(2) * (1 + 1j), 3j]
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_output_shape_matches_input():
    z = polar(1, np.linspace(0, np.pi, 7))
    # one square root per input element, so shape (7,)
    assert np.shape(sqrt_phase_unwrap(z)) == (7,)


# LOOKS WRONG: the formula is sqrt(|z|) exp(arg_unwrap(z)/2), but I would expect sqrt(|z|) exp(j arg_unwrap(z)/2), since without j the result is a non-negative real number and not a square root of z.
# NOT SETTLED: the unwrapping axis for multidimensional array_like input is not stated; should the phase be unwrapped along the first axis, the last axis, or another one?
