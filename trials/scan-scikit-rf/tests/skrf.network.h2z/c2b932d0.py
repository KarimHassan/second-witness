import numpy as np
import pytest

from skrf.network import h2z

# Definitions from the cited two-port convention:
#   h: [V1, I2]^T = h [I1, V2]^T
#   z: [V1, V2]^T = z [I1, I2]^T
# Solving the second h equation for V2 and substituting into the first gives
#   z11 = det(h)/h22,  z12 = h12/h22,  z21 = -h21/h22,  z22 = 1/h22


def test_real_valued_matrix():
    h = np.array([[[1, 2], [3, 4]]], dtype=complex)
    expected = np.array([[
        [-0.5, 0.5],     # (1*4 - 2*3)/4 = -2/4,  2/4
        [-0.75, 0.25],   # -3/4,                  1/4
    ]])
    np.testing.assert_allclose(h2z(h), expected)


def test_complex_valued_matrix():
    h = np.array([[[2 + 1j, 1j], [4, 2j]]])
    # det = (2+1j)(2j) - (1j)(4) = (-2+4j) - 4j = -2
    expected = np.array([[
        [1j, 0.5],       # -2/(2j) = 1j,   1j/(2j) = 0.5
        [2j, -0.5j],     # -4/(2j) = 2j,   1/(2j) = -0.5j
    ]])
    np.testing.assert_allclose(h2z(h), expected)


def test_resistive_t_network():
    # T network with series arms 10 and 20 ohm and shunt arm 30 ohm:
    # z = [[10+30, 30], [30, 20+30]] = [[40, 30], [30, 50]]
    # h11 = (40*50 - 30*30)/50 = 22, h12 = 30/50 = 0.6
    # h21 = -30/50 = -0.6,           h22 = 1/50 = 0.02
    h = np.array([[[22, 0.6], [-0.6, 0.02]]], dtype=complex)
    expected = np.array([[[40, 30], [30, 50]]])
    np.testing.assert_allclose(h2z(h), expected)


def test_each_frequency_is_converted_independently():
    h = np.array([
        [[1, 2], [3, 4]],
        [[22, 0.6], [-0.6, 0.02]],
        [[5, 0], [0, 0.1]],
    ], dtype=complex)
    expected = np.array([
        [[-0.5, 0.5], [-0.75, 0.25]],  # -2/4, 2/4, -3/4, 1/4
        [[40, 30], [30, 50]],          # 1.1/0.02... : (0.44+0.36)/0.02 = 40, 0.6/0.02, 0.6/0.02, 1/0.02
        [[5, 0], [0, 10]],             # 0.5/0.1, 0/0.1, -0/0.1, 1/0.1
    ])
    result = h2z(h)
    assert result.shape == (3, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_result_satisfies_defining_equations():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(7, 2, 2)) + 1j * rng.normal(size=(7, 2, 2))
    z = h2z(h)

    # Apply arbitrary port currents, obtain voltages from z,
    # then check that the same quantities satisfy the h equations.
    current = rng.normal(size=(7, 2, 1)) + 1j * rng.normal(size=(7, 2, 1))
    voltage = z @ current
    h_input = np.concatenate([current[:, :1], voltage[:, 1:]], axis=1)    # [I1, V2]
    h_output = np.concatenate([voltage[:, :1], current[:, 1:]], axis=1)   # [V1, I2]
    np.testing.assert_allclose(h @ h_input, h_output, rtol=1e-9, atol=1e-9)


def test_integer_dtype_input_is_not_truncated():
    h = np.array([[[1, 2], [3, 4]]])
    expected = np.array([[[-0.5, 0.5], [-0.75, 0.25]]])  # -2/4, 2/4, -3/4, 1/4
    np.testing.assert_allclose(h2z(h), expected)
