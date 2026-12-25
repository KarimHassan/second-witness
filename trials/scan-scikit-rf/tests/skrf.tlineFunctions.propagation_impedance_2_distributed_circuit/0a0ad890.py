import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.tlineFunctions import propagation_impedance_2_distributed_circuit


def test_returns_two_values():
    result = propagation_impedance_2_distributed_circuit(1 + 2j, 50)
    assert len(result) == 2


def test_real_characteristic_impedance_admittance_first():
    y, z = propagation_impedance_2_distributed_circuit(1 + 2j, 50)
    # Y' = (1+2j)/50 = 0.02+0.04j
    assert_allclose(y, 0.02 + 0.04j)
    # Z' = (1+2j)*50 = 50+100j
    assert_allclose(z, 50 + 100j)


def test_complex_characteristic_impedance():
    y, z = propagation_impedance_2_distributed_circuit(0.1 + 10j, 30 - 40j)
    # Y' = (0.1+10j)(30+40j)/(30^2+40^2) = (-397+304j)/2500 = -0.1588+0.1216j
    assert_allclose(y, -0.1588 + 0.1216j)
    # Z' = (0.1+10j)(30-40j) = 3-4j+300j+400 = 403+296j
    assert_allclose(z, 403 + 296j)


def test_real_inputs():
    y, z = propagation_impedance_2_distributed_circuit(3.0, 4.0)
    # Y' = 3/4 = 0.75
    assert_allclose(y, 0.75)
    # Z' = 3*4 = 12
    assert_allclose(z, 12.0)


def test_array_inputs_are_elementwise():
    gamma = np.array([1j, 2 + 2j, 3])
    z0 = np.array([50, 1 + 1j, 2j])
    y, z = propagation_impedance_2_distributed_circuit(gamma, z0)
    # Y' = [1j/50, (2+2j)/(1+1j), 3/2j] = [0.02j, 2, -1.5j]
    assert_allclose(y, np.array([0.02j, 2, -1.5j]))
    # Z' = [1j*50, (2+2j)(1+1j), 3*2j] = [50j, 4j, 6j]
    assert_allclose(z, np.array([50j, 4j, 6j]))


def test_array_gamma_with_scalar_impedance():
    gamma = np.array([1j, 2j, 4j])
    y, z = propagation_impedance_2_distributed_circuit(gamma, 50)
    # Y' = [1j, 2j, 4j]/50 = [0.02j, 0.04j, 0.08j]
    assert_allclose(y, np.array([0.02j, 0.04j, 0.08j]))
    # Z' = [1j, 2j, 4j]*50 = [50j, 100j, 200j]
    assert_allclose(z, np.array([50j, 100j, 200j]))


def test_list_inputs_are_array_like():
    y, z = propagation_impedance_2_distributed_circuit([1j, 2j], [50, 100])
    # Y' = [1j/50, 2j/100] = [0.02j, 0.02j]
    assert_allclose(y, np.array([0.02j, 0.02j]))
    # Z' = [1j*50, 2j*100] = [50j, 200j]
    assert_allclose(z, np.array([50j, 200j]))


# LOOKS WRONG: propagation_constant is documented as "distributed impedance", but it should be the complex propagation constant gamma, as in the description and formulas.
# LOOKS WRONG: characteristic_impedance is documented as "distributed impedance", but it should be the characteristic impedance Z0, which is not a per-unit-length quantity.
# LOOKS WRONG: Returns lists admittance then impedance, but the description says "distributed impedance and admittance" and gives Z' first, so callers could unpack in the wrong order (the tests follow Returns).
