import numpy as np
import pytest

from skrf.tlineFunctions import distributed_circuit_2_propagation_impedance

convert = distributed_circuit_2_propagation_impedance


def test_returns_propagation_constant_then_characteristic_impedance():
    # Y' = 0.5j, Z' = 8+6j
    gamma, z0 = convert(0.5j, 8 + 6j)
    # Z'Y' = (8+6j)(0.5j) = -3+4j = (1+2j)^2
    assert gamma == pytest.approx(1 + 2j)
    # Z'/Y' = (8+6j)/(0.5j) = 12-16j = (4-2j)^2
    assert z0 == pytest.approx(4 - 2j)


def test_keyword_arguments():
    gamma, z0 = convert(distributed_impedance=8 + 6j, distributed_admittance=0.5j)
    # sqrt((8+6j)(0.5j)) = sqrt(-3+4j) = 1+2j
    assert gamma == pytest.approx(1 + 2j)
    # sqrt((8+6j)/(0.5j)) = sqrt(12-16j) = 4-2j
    assert z0 == pytest.approx(4 - 2j)


def test_purely_resistive_and_conductive_line():
    # Y' = G = 0.01, Z' = R = 4
    gamma, z0 = convert(0.01, 4.0)
    # sqrt(4 * 0.01) = sqrt(0.04) = 0.2
    assert gamma == pytest.approx(0.2)
    # sqrt(4 / 0.01) = sqrt(400) = 20
    assert z0 == pytest.approx(20.0)


def test_lossless_line():
    # Y' = 2j, Z' = 5000j
    gamma, z0 = convert(2j, 5000j)
    # sqrt(5000j * 2j) = sqrt(-10000) = 100j
    assert gamma == pytest.approx(100j)
    # sqrt(5000j / 2j) = sqrt(2500) = 50
    assert z0 == pytest.approx(50)


def test_array_input_is_elementwise():
    y = np.array([0.5j, 0.01 + 0j, 2j])
    z = np.array([8 + 6j, 4 + 0j, 5000j])
    gamma, z0 = convert(y, z)
    # sqrt(z*y): sqrt(-3+4j) = 1+2j, sqrt(0.04) = 0.2, sqrt(-10000) = 100j
    np.testing.assert_allclose(gamma, [1 + 2j, 0.2, 100j], rtol=1e-12, atol=1e-12)
    # sqrt(z/y): sqrt(12-16j) = 4-2j, sqrt(400) = 20, sqrt(2500) = 50
    np.testing.assert_allclose(z0, [4 - 2j, 20, 50], rtol=1e-12, atol=1e-12)


def test_list_input_is_array_like():
    gamma, z0 = convert([0.5j, 2j], [8 + 6j, 5000j])
    # sqrt(-3+4j) = 1+2j, sqrt(-10000) = 100j
    np.testing.assert_allclose(gamma, [1 + 2j, 100j], rtol=1e-12, atol=1e-12)
    # sqrt(12-16j) = 4-2j, sqrt(2500) = 50
    np.testing.assert_allclose(z0, [4 - 2j, 50], rtol=1e-12, atol=1e-12)


def test_rlgc_line_over_frequency_satisfies_defining_relations():
    w = 2 * np.pi * np.array([1e3, 1e6, 1e9, 1e11])
    # Z' = R + jwL with R = 2, L = 250e-9
    z = 2.0 + 1j * w * 250e-9
    # Y' = G + jwC with G = 1e-5, C = 100e-12
    y = 1e-5 + 1j * w * 100e-12
    gamma, z0 = convert(y, z)
    # gamma^2 = Z'Y'
    np.testing.assert_allclose(gamma**2, z * y, rtol=1e-10)
    # Z0^2 = Z'/Y'
    np.testing.assert_allclose(z0**2, z / y, rtol=1e-10)
    # sqrt(Z'/Y') * sqrt(Z'Y') = Z' for a passive line
    np.testing.assert_allclose(gamma * z0, z, rtol=1e-10)
    # passive line: attenuation, phase constant and Re(Z0) are positive
    assert np.all(gamma.real > 0)
    assert np.all(gamma.imag > 0)
    assert np.all(z0.real > 0)


# LOOKS WRONG: Returns describes propagation_constant as "distributed impedance", I would expect "propagation constant", because gamma = sqrt(Z'Y') is not an impedance.
# LOOKS WRONG: Returns describes characteristic_impedance as "distributed impedance", I would expect "characteristic impedance", because Z0 = sqrt(Z'/Y') is not the per-length impedance Z'.

# NOT SETTLED: the square-root branch is not stated, so which signs of gamma and Z0 should be returned for active inputs (negative R or G)?
