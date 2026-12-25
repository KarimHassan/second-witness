import numpy as np
import pytest

from skrf.network import y2z


def _check(y, expected):
    z = y2z(y)
    assert z.shape == expected.shape
    np.testing.assert_allclose(z, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "y_value, z_value",
    [
        (0.02 + 0j, 50 + 0j),  # 1 / 0.02 = 50
        (0.01 + 0.01j, 50 - 50j),  # 1/(0.01(1+j)) = 100(1-j)/2 = 50-50j
        (-0.04j, 25j),  # 1/(-0.04j) = j/0.04 = 25j
        (-0.5 + 0j, -2 + 0j),  # 1 / -0.5 = -2
    ],
)
def test_one_port_is_reciprocal(y_value, z_value):
    y = np.array([[[y_value]]], dtype=complex)
    expected = np.array([[[z_value]]], dtype=complex)
    _check(y, expected)


def test_two_port_real_matrix():
    y = np.array([[[2, 1], [1, 1]]], dtype=complex)
    # det = 2*1 - 1*1 = 1; inverse = [[1, -1], [-1, 2]] / 1
    expected = np.array([[[1, -1], [-1, 2]]], dtype=complex)
    _check(y, expected)


def test_two_port_non_reciprocal_complex():
    y = np.array([[[1 + 1j, 2], [0.5j, 1]]], dtype=complex)
    # det = (1+j)*1 - 2*0.5j = 1; inverse = [[1, -2], [-0.5j, 1+j]] / 1
    expected = np.array([[[1, -2], [-0.5j, 1 + 1j]]], dtype=complex)
    _check(y, expected)


def test_two_port_pi_network():
    # shunt 0.01 S, series 0.04 S, shunt 0.02 S
    y = np.array([[[0.05, -0.04], [-0.04, 0.06]]], dtype=complex)
    # det = 0.05*0.06 - 0.04**2 = 0.0014
    # z = [[0.06, 0.04], [0.04, 0.05]] / 0.0014
    #   = [[300/7, 200/7], [200/7, 250/7]]
    expected = np.array(
        [[[300 / 7, 200 / 7], [200 / 7, 250 / 7]]], dtype=complex
    )
    _check(y, expected)


def test_three_port_diagonal():
    y = np.diag([0.1, 0.2j, -0.5]).astype(complex)[np.newaxis]
    # 1/0.1 = 10; 1/0.2j = -5j; 1/-0.5 = -2
    expected = np.diag([10, -5j, -2]).astype(complex)[np.newaxis]
    _check(y, expected)


def test_three_port_triangular():
    y = np.array([[[1, 2, 0], [0, 1, 3], [0, 0, 1]]], dtype=complex)
    # back substitution: z12 = -2, z23 = -3, z13 = 2*3 - 0 = 6
    expected = np.array(
        [[[1, -2, 6], [0, 1, -3], [0, 0, 1]]], dtype=complex
    )
    _check(y, expected)


def test_each_frequency_is_inverted_independently():
    y = np.array(
        [
            [[2, 1], [1, 1]],
            [[0, 0.5], [0.25, 0]],
            [[1j, 0], [0, 2]],
        ],
        dtype=complex,
    )
    expected = np.array(
        [
            [[1, -1], [-1, 2]],  # det = 1
            [[0, 4], [2, 0]],  # det = -0.125; [[0,-0.5],[-0.25,0]]/det
            [[-1j, 0], [0, 0.5]],  # 1/j = -j; 1/2 = 0.5
        ],
        dtype=complex,
    )
    _check(y, expected)


@pytest.mark.parametrize("nports", [1, 2, 3, 5])
def test_product_with_input_is_identity(nports):
    rng = np.random.default_rng(1234)
    shape = (4, nports, nports)
    y = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    # diagonal loading keeps every matrix well conditioned
    y = y + 4 * nports * np.eye(nports)
    z = y2z(y)
    identity = np.broadcast_to(np.eye(nports), shape)
    assert z.shape == shape
    np.testing.assert_allclose(y @ z, identity, rtol=0, atol=1e-10)
    np.testing.assert_allclose(z @ y, identity, rtol=0, atol=1e-10)

# NOT SETTLED: the documentation gives no array shape for `y`; should a single (n, n) matrix be accepted, or only a stack shaped (nfreqs, nports, nports)?
