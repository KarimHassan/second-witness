import numpy as np
import pytest

from skrf.tlineFunctions import reflection_coefficient_2_propagation_constant as rc2gamma

# All cases keep |2*beta*d| < pi, so the complex logarithm has one natural value.


def test_lossless_line_has_positive_imaginary_gamma():
    # Gamma_in/Gamma_l = -1j = exp(-j*pi/2)
    # gamma = -1/(2*1) * (-j*pi/2) = j*pi/4
    result = rc2gamma(-1j, 1.0, 1.0)
    assert result == pytest.approx(1j * np.pi / 4)


def test_pure_attenuation():
    # Gamma_in/Gamma_l = exp(-0.4)
    # gamma = -1/(2*2) * (-0.4) = 0.1
    result = rc2gamma(0.5 * np.exp(-0.4), 0.5, 2.0)
    assert result == pytest.approx(0.1 + 0j)


def test_attenuation_and_phase():
    # Gamma_in/Gamma_l = -0.5j = 0.5*exp(-j*pi/2)
    # gamma = -1/(2*0.5) * (ln(0.5) - j*pi/2) = ln(2) + j*pi/2
    result = rc2gamma(-0.25j, 0.5, 0.5)
    assert result == pytest.approx(np.log(2) + 1j * np.pi / 2)


def test_complex_load():
    # gamma = 0.2 + 3j, d = 0.25
    # Gamma_in = Gamma_l * exp(-2*gamma*d) = Gamma_l * exp(-0.1 - 1.5j)
    gamma_l = 0.3 + 0.4j
    gamma_in = gamma_l * np.exp(-0.1 - 1.5j)
    result = rc2gamma(gamma_in, gamma_l, 0.25)
    assert result == pytest.approx(0.2 + 3j)


def test_common_factor_of_reflection_coefficients_cancels():
    # Only Gamma_in/Gamma_l enters: -0.5j in both calls
    # gamma = -1/(2*0.5) * ln(-0.5j) = ln(2) + j*pi/2
    factor = 0.6 * np.exp(0.7j)
    result = rc2gamma(-0.5j * factor, factor, 0.5)
    assert result == pytest.approx(np.log(2) + 1j * np.pi / 2)


def test_array_reflection_coefficients():
    # gamma = [0.1+1j, 0.5+2j], d = 0.5, so Gamma_in = Gamma_l * exp(-gamma)
    expected = np.array([0.1 + 1j, 0.5 + 2j])
    gamma_l = np.array([0.8 + 0j, -0.2 + 0.5j])
    gamma_in = gamma_l * np.exp(-expected)
    result = rc2gamma(gamma_in, gamma_l, 0.5)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_array_lengths():
    # gamma = 0.3 + 1.2j, Gamma_l = 0.9
    # Gamma_in = 0.9 * exp(-2*(0.3+1.2j)*d) for each d; largest 2*beta*d = 2.4
    d = np.array([0.1, 0.5, 1.0])
    gamma_in = 0.9 * np.exp(-2 * (0.3 + 1.2j) * d)
    result = rc2gamma(gamma_in, 0.9, d)
    np.testing.assert_allclose(result, np.full(3, 0.3 + 1.2j), rtol=1e-12)


# LOOKS WRONG: the summary says gamma is found from "the reflection coefficient and characteristic impedance of the medium", I would expect "input and load reflection coefficients and line length", because the signature and equation use no characteristic impedance.

# NOT SETTLED: phase wrapping when |2*beta*d| exceeds pi, where the principal logarithm can give a negative imaginary part; should the function return that principal value, or resolve the branch (and using what information) to keep forward propagation positive?
