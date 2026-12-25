import numpy as np
import pytest

from skrf.tlineFunctions import reflection_coefficient_at_theta


def test_zero_theta_returns_gamma0():
    # (0.3+0.4j) * e^0 = 0.3+0.4j
    result = reflection_coefficient_at_theta(0.3 + 0.4j, 0)
    assert result == pytest.approx(0.3 + 0.4j)


def test_real_theta_attenuates():
    # theta = ln(2)/2, e^(-2 theta) = e^(-ln 2) = 0.5; 0.8 * 0.5 = 0.4
    result = reflection_coefficient_at_theta(0.8, np.log(2) / 2)
    assert result == pytest.approx(0.4)


def test_negative_real_theta_grows():
    # theta = -ln(2)/2, e^(-2 theta) = e^(ln 2) = 2; 0.25 * 2 = 0.5
    result = reflection_coefficient_at_theta(0.25, -np.log(2) / 2)
    assert result == pytest.approx(0.5)


def test_imaginary_theta_quarter_pi():
    # e^(-2j pi/4) = e^(-j pi/2) = -j; 0.5 * -j = -0.5j
    result = reflection_coefficient_at_theta(0.5, 1j * np.pi / 4)
    assert result == pytest.approx(-0.5j)


def test_imaginary_theta_half_pi():
    # e^(-2j pi/2) = e^(-j pi) = -1; 0.5 * -1 = -0.5
    result = reflection_coefficient_at_theta(0.5, 1j * np.pi / 2)
    assert result == pytest.approx(-0.5)


def test_negative_imaginary_theta():
    # e^(-2 * -j pi/4) = e^(j pi/2) = j; 0.5 * j = 0.5j
    result = reflection_coefficient_at_theta(0.5, -1j * np.pi / 4)
    assert result == pytest.approx(0.5j)


def test_complex_theta_attenuates_and_rotates():
    # e^(-2 (ln2/2 + j pi/4)) = 0.5 * -j = -0.5j
    # (0.6+0.2j) * -0.5j = -0.3j + 0.1 = 0.1-0.3j
    theta = np.log(2) / 2 + 1j * np.pi / 4
    result = reflection_coefficient_at_theta(0.6 + 0.2j, theta)
    assert result == pytest.approx(0.1 - 0.3j)


def test_array_theta_with_scalar_gamma0():
    # theta = [0, j pi/4, j pi/2] gives factors [1, -j, -1]
    # 0.5 * factors = [0.5, -0.5j, -0.5]
    theta = np.array([0, 1j * np.pi / 4, 1j * np.pi / 2])
    result = reflection_coefficient_at_theta(0.5, theta)
    np.testing.assert_allclose(result, [0.5, -0.5j, -0.5], atol=1e-12)


def test_array_gamma0_with_scalar_theta():
    # factor e^(-j pi/2) = -j
    # [1, 0.5j, 0.3+0.4j] * -j = [-j, 0.5, 0.4-0.3j]
    gamma0 = np.array([1, 0.5j, 0.3 + 0.4j])
    result = reflection_coefficient_at_theta(gamma0, 1j * np.pi / 4)
    np.testing.assert_allclose(result, [-1j, 0.5, 0.4 - 0.3j], atol=1e-12)


def test_matching_arrays_are_elementwise():
    # factors: theta = ln(2)/2 -> 0.5; theta = j pi/2 -> -1
    # [0.8 * 0.5, 0.2 * -1] = [0.4, -0.2]
    gamma0 = np.array([0.8, 0.2])
    theta = np.array([np.log(2) / 2, 1j * np.pi / 2])
    result = reflection_coefficient_at_theta(gamma0, theta)
    np.testing.assert_allclose(result, [0.4, -0.2], atol=1e-12)


def test_list_inputs_are_accepted_as_array_like():
    # factors: theta = 0 -> 1; theta = j pi/2 -> -1
    # [0.5 * 1, 0.25 * -1] = [0.5, -0.25]
    result = reflection_coefficient_at_theta([0.5, 0.25], [0, 1j * np.pi / 2])
    np.testing.assert_allclose(result, [0.5, -0.25], atol=1e-12)


# LOOKS WRONG: theta is called "electrical length" with Gamma0 * e^(-2 theta), whereas electrical length usually means real beta*l, needing e^(-2j theta); the formula holds only if theta means gamma*l (imaginary for a lossless line), which should be stated.
