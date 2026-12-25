import numpy as np
import pytest

from skrf.network import a2z


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_general_nonreciprocal_matrix():
    a = np.array([[[2, 3], [4, 5]]], dtype=complex)
    # det = 2*5 - 3*4 = -2
    expected = np.array([[
        [0.5, -0.5],   # A/C = 2/4, det/C = -2/4
        [0.25, 1.25],  # 1/C = 1/4, D/C = 5/4
    ]])
    check(a2z(a), expected)


def test_complex_entries():
    a = np.array([[[1 + 1j, 2], [1j, 3]]], dtype=complex)
    # det = (1+1j)*3 - 2*1j = 3+1j
    expected = np.array([[
        [1 - 1j, 1 - 3j],  # (1+1j)/1j, (3+1j)/1j
        [-1j, -3j],        # 1/1j, 3/1j
    ]])
    check(a2z(a), expected)


def test_integer_input_is_not_truncated():
    a = np.array([[[2, 3], [4, 5]]])
    # det = 10 - 12 = -2
    # [[2/4, -2/4], [1/4, 5/4]]
    expected = np.array([[[0.5, -0.5], [0.25, 1.25]]])
    check(a2z(a), expected)


def test_shunt_admittance():
    y = 0.02 + 0.01j
    a = np.array([[[1, 0], [y, 1]]], dtype=complex)
    # 1/y = (0.02-0.01j)/(0.02**2+0.01**2) = (0.02-0.01j)/0.0005 = 40-20j
    # A = D = det = 1, so every z entry is 1/y
    expected = np.full((1, 2, 2), 40 - 20j)
    check(a2z(a), expected)


def test_t_network():
    # series 10, shunt 50, series 20
    # A = 1 + 10/50 = 1.2
    # B = 10 + 20 + 10*20/50 = 34
    # C = 1/50 = 0.02
    # D = 1 + 20/50 = 1.4
    a = np.array([[[1.2, 34], [0.02, 1.4]]], dtype=complex)
    # z11 = 10+50, z12 = z21 = 50, z22 = 20+50
    expected = np.array([[[60, 50], [50, 70]]])
    check(a2z(a), expected)


def test_lossless_transmission_line():
    z0 = 50.0
    theta = np.pi / 4
    a = np.array([[
        [np.cos(theta), 1j * z0 * np.sin(theta)],
        [1j * np.sin(theta) / z0, np.cos(theta)],
    ]])
    z_diag = -50j                # -1j*z0*cot(pi/4) = -50j
    z_off = -50j * np.sqrt(2)    # -1j*z0/sin(pi/4) = -50j*sqrt(2)
    expected = np.array([[[z_diag, z_off], [z_off, z_diag]]])
    check(a2z(a), expected)


def test_gyrator_sign_of_transfer_terms():
    r = 25.0
    a = np.array([[[0, r], [1 / r, 0]]], dtype=complex)
    # det = 0 - r*(1/r) = -1
    # z11 = 0/C = 0, z12 = -1/(1/25) = -25
    # z21 = 1/(1/25) = 25, z22 = 0/C = 0
    expected = np.array([[[0, -25], [25, 0]]])
    check(a2z(a), expected)


@pytest.mark.parametrize("nfreq", [1, 2, 3, 7])
def test_output_shape(nfreq):
    a = np.tile(np.array([[2, 3], [4, 5]], dtype=complex), (nfreq, 1, 1))
    assert a2z(a).shape == (nfreq, 2, 2)


def test_each_frequency_converted_independently():
    a = np.array([
        [[2, 3], [4, 5]],
        [[1, 0], [0.5, 1]],
        [[0, 10], [0.1, 0]],
    ], dtype=complex)
    expected = np.array([
        [[0.5, -0.5], [0.25, 1.25]],  # det=-2, C=4: 2/4, -2/4, 1/4, 5/4
        [[2, 2], [2, 2]],             # det=1, C=0.5: every entry 1/0.5
        [[0, -10], [10, 0]],          # det=-1, C=0.1: 0, -1/0.1, 1/0.1, 0
    ])
    check(a2z(a), expected)


def test_satisfies_two_port_defining_equations():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2))
    z = a2z(a)
    # choose V2 and I2 (I2 flowing into port 2)
    v2 = rng.normal(size=5) + 1j * rng.normal(size=5)
    i2 = rng.normal(size=5) + 1j * rng.normal(size=5)
    # [V1, I1] = ABCD @ [V2, -I2]
    v1 = a[:, 0, 0] * v2 - a[:, 0, 1] * i2
    i1 = a[:, 1, 0] * v2 - a[:, 1, 1] * i2
    # [V1, V2] = Z @ [I1, I2]
    np.testing.assert_allclose(z[:, 0, 0] * i1 + z[:, 0, 1] * i2, v1, rtol=1e-9)
    np.testing.assert_allclose(z[:, 1, 0] * i1 + z[:, 1, 1] * i2, v2, rtol=1e-9)
