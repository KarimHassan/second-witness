import numpy as np
import pytest

from skrf.network import z2a


# ABCD definition (two-port network, the cited source):
#   [V1, I1]^T = [[A, B], [C, D]] [V2, -I2]^T,   with V = Z I
# which gives, for z21 != 0:
#   A = z11/z21, B = (z11*z22 - z12*z21)/z21, C = 1/z21, D = z22/z21


def test_nonreciprocal_real_values():
    z = np.array([[[10, 2], [5, 20]]], dtype=complex)
    expected = np.array([[
        [2, 38],    # A = 10/5 = 2,   B = (10*20 - 2*5)/5 = 190/5 = 38
        [0.2, 4],   # C = 1/5 = 0.2,  D = 20/5 = 4
    ]], dtype=complex)
    np.testing.assert_allclose(z2a(z), expected)


def test_complex_values():
    z = np.array([[[1 + 2j, 3], [1j, 4 - 1j]]])
    # det = (1+2j)(4-1j) - 3*1j = (6+7j) - 3j = 6+4j
    expected = np.array([[
        [2 - 1j, 4 - 6j],   # A = (1+2j)/1j = 2-1j,  B = (6+4j)/1j = 4-6j
        [-1j, -1 - 4j],     # C = 1/1j = -1j,        D = (4-1j)/1j = -1-4j
    ]])
    np.testing.assert_allclose(z2a(z), expected)


def test_t_network():
    # Series Z1=10, shunt Z3=5, series Z2=20:
    # z11 = Z1+Z3 = 15, z12 = z21 = Z3 = 5, z22 = Z2+Z3 = 25
    z = np.array([[[15, 5], [5, 25]]], dtype=complex)
    expected = np.array([[
        [3, 70],    # A = 1 + 10/5 = 3,  B = 10 + 20 + 10*20/5 = 70
        [0.2, 5],   # C = 1/5 = 0.2,     D = 1 + 20/5 = 5
    ]], dtype=complex)
    np.testing.assert_allclose(z2a(z), expected)


def test_shunt_impedance():
    # A shunt impedance of 50 ohm has all four z entries equal to 50
    z = np.full((1, 2, 2), 50, dtype=complex)
    expected = np.array([[
        [1, 0],      # A = 50/50 = 1,  B = (2500 - 2500)/50 = 0
        [0.02, 1],   # C = 1/50 = 0.02, D = 50/50 = 1
    ]], dtype=complex)
    np.testing.assert_allclose(z2a(z), expected, atol=1e-12)


def test_multiple_frequencies_are_converted_independently():
    z = np.array([
        [[10, 2], [5, 20]],
        [[15, 5], [5, 25]],
        [[8, 1], [2, 4]],
    ], dtype=complex)
    expected = np.array([
        [[2, 38], [0.2, 4]],   # 10/5, 190/5, 1/5, 20/5
        [[3, 70], [0.2, 5]],   # 15/5, 350/5, 1/5, 25/5
        [[4, 15], [0.5, 2]],   # 8/2, (32-2)/2, 1/2, 4/2
    ], dtype=complex)
    result = z2a(z)
    assert result.shape == (3, 2, 2)
    np.testing.assert_allclose(result, expected)


def test_real_float_input():
    z = np.array([[[8.0, 1.0], [2.0, 4.0]]])
    # A = 8/2 = 4, B = (32-2)/2 = 15, C = 1/2 = 0.5, D = 4/2 = 2
    expected = np.array([[[4, 15], [0.5, 2]]])
    np.testing.assert_allclose(z2a(z), expected)


def test_integer_input_is_not_truncated():
    z = np.array([[[10, 2], [5, 20]]])
    # A = 10/5 = 2, B = 190/5 = 38, C = 1/5 = 0.2, D = 20/5 = 4
    expected = np.array([[[2, 38], [0.2, 4]]])
    np.testing.assert_allclose(z2a(z), expected)


def test_satisfies_abcd_defining_relation():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2))
    abcd = z2a(z)
    # Columns of `currents` are two independent excitations [I1, I2]
    currents = np.broadcast_to(np.eye(2), (5, 2, 2))
    voltages = z @ currents
    port1 = np.stack([voltages[:, 0, :], currents[:, 0, :]], axis=1)    # [V1, I1]
    port2 = np.stack([voltages[:, 1, :], -currents[:, 1, :]], axis=1)   # [V2, -I2]
    np.testing.assert_allclose(abcd @ port2, port1, atol=1e-10)


def test_reciprocal_network_has_unit_determinant():
    z = np.array([[[30 + 4j, 7 - 2j], [7 - 2j, 45 - 9j]]])
    # z12 = z21, so AD - BC = z12/z21 = 1
    abcd = z2a(z)
    det = abcd[:, 0, 0] * abcd[:, 1, 1] - abcd[:, 0, 1] * abcd[:, 1, 0]
    np.testing.assert_allclose(det, [1], atol=1e-12)


# LOOKS WRONG: the Returns section says "scattering transfer parameters (aka wave cascading matrix)", I would expect the ABCD (chain/transmission) matrix, because the summary and return name say abcd and the wave cascading matrix is the T-parameters, a different quantity.
