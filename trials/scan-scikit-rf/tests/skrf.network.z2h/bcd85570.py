import numpy as np
import pytest

from skrf.network import z2h


def _sample_z():
    return np.array(
        [
            [[10 + 0j, 2 + 0j], [3 + 0j, 5 + 0j]],
            [[1 + 1j, 2 + 0j], [0 + 3j, 0 + 2j]],
        ],
        dtype=complex,
    )


def _expected_h():
    return np.array(
        [
            [
                # det = 10*5 - 2*3 = 44; h11 = 44/5 = 8.8; h12 = 2/5 = 0.4
                [8.8, 0.4],
                # h21 = -3/5 = -0.6; h22 = 1/5 = 0.2
                [-0.6, 0.2],
            ],
            [
                # det = (1+1j)(2j) - (2)(3j) = -2-4j
                # h11 = (-2-4j)/(2j) = -2+1j; h12 = 2/(2j) = -1j
                [-2 + 1j, -1j],
                # h21 = -(3j)/(2j) = -1.5; h22 = 1/(2j) = -0.5j
                [-1.5, -0.5j],
            ],
        ],
        dtype=complex,
    )


def test_z2h_known_values():
    np.testing.assert_allclose(z2h(_sample_z()), _expected_h(), rtol=1e-12, atol=1e-12)


def test_z2h_output_shape():
    assert z2h(_sample_z()).shape == (2, 2, 2)


def test_z2h_single_frequency():
    z = _sample_z()[:1]
    h = z2h(z)
    assert h.shape == (1, 2, 2)
    np.testing.assert_allclose(h, _expected_h()[:1], rtol=1e-12, atol=1e-12)


def test_z2h_t_network():
    # T network: Za = 10, Zb = 20, shunt Zc = 30
    # z11 = 10+30 = 40; z22 = 20+30 = 50; z12 = z21 = 30
    z = np.array([[[40, 30], [30, 50]]], dtype=complex)
    # h11 = Za + Zb||Zc = 10 + 20*30/50 = 22; h12 = 30/50 = 0.6
    # h21 = -30/50 = -0.6; h22 = 1/50 = 0.02
    expected = np.array([[[22, 0.6], [-0.6, 0.02]]], dtype=complex)
    np.testing.assert_allclose(z2h(z), expected, rtol=1e-12, atol=1e-12)


def test_z2h_integer_valued_input():
    z = np.array([[[10, 2], [3, 5]]])
    # det = 50 - 6 = 44; h = [[44/5, 2/5], [-3/5, 1/5]]
    expected = np.array([[[8.8, 0.4], [-0.6, 0.2]]])
    np.testing.assert_allclose(z2h(z), expected, rtol=1e-12, atol=1e-12)


def test_z2h_satisfies_defining_equations():
    rng = np.random.default_rng(1234)
    z = rng.normal(size=(7, 2, 2)) + 1j * rng.normal(size=(7, 2, 2))
    z[:, 1, 1] += 5
    current = rng.normal(size=(7, 2)) + 1j * rng.normal(size=(7, 2))
    voltage = np.einsum("fij,fj->fi", z, current)

    h = z2h(z)

    # hybrid definition: [V1, I2] = H [I1, V2]
    independent = np.stack([current[:, 0], voltage[:, 1]], axis=1)
    dependent = np.stack([voltage[:, 0], current[:, 1]], axis=1)
    np.testing.assert_allclose(
        np.einsum("fij,fj->fi", h, independent), dependent, rtol=1e-10, atol=1e-10
    )
