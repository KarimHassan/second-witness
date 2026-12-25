import numpy as np
import pytest

from skrf.network import Network, chopinhalf


def _net(s, f=None, z0=50):
    s = np.asarray(s, dtype=complex)
    if f is None:
        f = np.arange(1, s.shape[0] + 1) * 1e9
    return Network(f=f, s=s, z0=z0, f_unit="Hz")


def _cascade_with_itself(a11, a22, a12):
    # Signal flow graph of A port2 -> A port1, with a21 = a12:
    # b11 = a11 + a12^2 * a11 / (1 - a11*a22)
    # b22 = a22 + a12^2 * a22 / (1 - a11*a22)
    # b12 = b21 = a12^2 / (1 - a11*a22)
    a11, a22, a12 = (np.asarray(x, dtype=complex) for x in (a11, a22, a12))
    loop = 1 - a11 * a22
    s = np.zeros((a11.size, 2, 2), dtype=complex)
    s[:, 0, 0] = a11 + a12**2 * a11 / loop
    s[:, 1, 1] = a22 + a12**2 * a22 / loop
    s[:, 0, 1] = a12**2 / loop
    s[:, 1, 0] = a12**2 / loop
    return s


def test_documented_equations_on_real_values():
    b = _net([[[0.3, 0.5], [0.5, 0.1]]])
    a = chopinhalf(b)
    # a11 = 0.3 / (1 + 0.5) = 0.2
    np.testing.assert_allclose(a.s[0, 0, 0], 0.2, atol=1e-12)
    # a22 = 0.1 / (1 + 0.5) = 1/15
    np.testing.assert_allclose(a.s[0, 1, 1], 1 / 15, atol=1e-12)
    # a12^2 = 0.5 * (1 - 0.3*0.1/1.5^2) = 0.5 * (1 - 1/75) = 37/75
    np.testing.assert_allclose(a.s[0, 0, 1] ** 2, 37 / 75, atol=1e-12)
    np.testing.assert_allclose(a.s[0, 1, 0] ** 2, 37 / 75, atol=1e-12)


def test_recovers_asymmetric_half():
    # A: a11 = 0.2, a22 = 0.4, a12^2 = 0.5^2 = 0.25; 1 - a11*a22 = 0.92
    b11 = 0.2 + 0.25 * 0.2 / 0.92
    b22 = 0.4 + 0.25 * 0.4 / 0.92
    b12 = 0.25 / 0.92
    a = chopinhalf(_net([[[b11, b12], [b12, b22]]]))
    np.testing.assert_allclose(a.s[0, 0, 0], 0.2, atol=1e-12)
    np.testing.assert_allclose(a.s[0, 1, 1], 0.4, atol=1e-12)
    np.testing.assert_allclose(a.s[0, 0, 1] ** 2, 0.25, atol=1e-12)
    np.testing.assert_allclose(a.s[0, 1, 0] ** 2, 0.25, atol=1e-12)


def test_matched_line_is_halved():
    # A matched line: a11 = a22 = 0, a12 = exp(-j*theta)
    # B: b11 = b22 = 0, b12 = exp(-2j*theta)
    theta = np.array([0.1, 0.7, 1.3, 2.0, 2.9])
    s = np.zeros((theta.size, 2, 2), dtype=complex)
    s[:, 0, 1] = s[:, 1, 0] = np.exp(-2j * theta)
    a = chopinhalf(_net(s))
    np.testing.assert_allclose(a.s[:, 0, 0], 0, atol=1e-12)
    np.testing.assert_allclose(a.s[:, 1, 1], 0, atol=1e-12)
    # a12^2 = b21 * (1 - 0) = exp(-2j*theta)
    np.testing.assert_allclose(a.s[:, 0, 1] ** 2, np.exp(-2j * theta), atol=1e-12)
    np.testing.assert_allclose(a.s[:, 1, 0] ** 2, np.exp(-2j * theta), atol=1e-12)


def test_recovers_complex_multifrequency_half():
    a11 = np.array([0.1 + 0.2j, -0.3 + 0.1j, 0.25 - 0.15j])
    a22 = np.array([-0.2 + 0.05j, 0.15 - 0.25j, 0.3 + 0.3j])
    a12 = np.array([0.8 - 0.3j, 0.4 - 0.6j, -0.2 - 0.7j])
    a = chopinhalf(_net(_cascade_with_itself(a11, a22, a12)))
    np.testing.assert_allclose(a.s[:, 0, 0], a11, atol=1e-12)
    np.testing.assert_allclose(a.s[:, 1, 1], a22, atol=1e-12)
    np.testing.assert_allclose(a.s[:, 0, 1] ** 2, a12**2, atol=1e-12)
    np.testing.assert_allclose(a.s[:, 1, 0] ** 2, a12**2, atol=1e-12)


def test_result_is_reciprocal():
    s = _cascade_with_itself(
        [0.1 + 0.2j, -0.3 + 0.1j],
        [-0.2 + 0.05j, 0.15 - 0.25j],
        [0.8 - 0.3j, 0.4 - 0.6j],
    )
    a = chopinhalf(_net(s))
    np.testing.assert_allclose(a.s[:, 0, 1], a.s[:, 1, 0], atol=1e-12)


def test_returns_two_port_network_on_same_frequencies_and_impedance():
    f = np.array([1e9, 2.5e9, 7e9])
    s = _cascade_with_itself([0.1, 0.2, 0.3], [0.2, 0.1, 0.0], [0.7, 0.6, 0.5])
    a = chopinhalf(_net(s, f=f, z0=50))
    assert isinstance(a, Network)
    assert a.s.shape == (3, 2, 2)
    np.testing.assert_allclose(a.f, f)
    np.testing.assert_allclose(a.z0, 50)


# LOOKS WRONG: "a_{12}^2 = b_{21}(1-\frac{b_{11}b_{22}}{(1+b_{12})^2}" is missing its closing parenthesis; expected b_{21}(1 - b_{11}b_{22}/(1+b_{12})^2).
# LOOKS WRONG: "B = A\cdot A" reads as a matrix product of S-parameters; expected a cascade (B = A ** A), because S-matrices do not multiply under cascading.

# NOT SETTLED: the equations give only a12^2, so which square root should be returned as a12 and a21, and should it be chosen for phase continuity across frequency?
