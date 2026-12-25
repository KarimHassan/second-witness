import numpy as np
import pytest

from skrf.network import z2y


def _assert_close(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "z_value, y_value",
    [
        (50 + 0j, 0.02 + 0j),  # 1/50 = 0.02
        (3 + 4j, 0.12 - 0.16j),  # (3-4j)/(3^2+4^2) = (3-4j)/25
        (-2j, 0.5j),  # 1/(-2j) = j/2
        (-4 + 0j, -0.25 + 0j),  # 1/(-4) = -0.25
    ],
)
def test_one_port_is_reciprocal(z_value, y_value):
    z = np.array([[[z_value]]], dtype=complex)
    _assert_close(z2y(z), [[[y_value]]])


def test_two_port_non_symmetric_real():
    z = np.array([[[4, 1], [2, 3]]], dtype=complex)
    # det = 4*3 - 1*2 = 10
    # y = [[3, -1], [-2, 4]] / 10 = [[0.3, -0.1], [-0.2, 0.4]]
    expected = [[[0.3, -0.1], [-0.2, 0.4]]]
    _assert_close(z2y(z), expected)


def test_two_port_complex():
    z = np.array([[[1 + 1j, 2], [0, 1 - 1j]]], dtype=complex)
    # det = (1+1j)*(1-1j) - 2*0 = 2
    # y = [[1-1j, -2], [0, 1+1j]] / 2
    expected = [[[0.5 - 0.5j, -1], [0, 0.5 + 0.5j]]]
    _assert_close(z2y(z), expected)


def test_three_port_upper_triangular():
    z = np.array([[[1, 1, 0], [0, 1, 1], [0, 0, 1]]], dtype=complex)
    # back substitution: rows of inverse are [1,-1,1], [0,1,-1], [0,0,1]
    expected = [[[1, -1, 1], [0, 1, -1], [0, 0, 1]]]
    _assert_close(z2y(z), expected)


def test_three_port_with_zero_diagonal_entries():
    z = np.array([[[2, 0, 0], [0, 0, 1], [0, 4j, 0]]], dtype=complex)
    # block diagonal: 1/2 = 0.5
    # [[0, 1], [4j, 0]]^-1 = [[0, 1/(4j)], [1, 0]] = [[0, -0.25j], [1, 0]]
    expected = [[[0.5, 0, 0], [0, 0, -0.25j], [0, 1, 0]]]
    _assert_close(z2y(z), expected)


def test_each_frequency_is_inverted_independently():
    z = np.array(
        [
            [[4, 1], [2, 3]],
            [[2, 0], [0, 5j]],
            [[0, 10], [20, 0]],
        ],
        dtype=complex,
    )
    expected = [
        [[0.3, -0.1], [-0.2, 0.4]],  # [[3,-1],[-2,4]]/(12-2)
        [[0.5, 0], [0, -0.2j]],  # 1/2 = 0.5, 1/(5j) = -0.2j
        [[0, 0.05], [0.1, 0]],  # [[0,-10],[-20,0]]/(0-200)
    ]
    _assert_close(z2y(z), expected)


def test_array_like_nested_list_input():
    z = [[[4 + 0j, 1 + 0j], [2 + 0j, 3 + 0j]]]
    # det = 12 - 2 = 10
    expected = [[[0.3, -0.1], [-0.2, 0.4]]]
    _assert_close(z2y(z), expected)


@pytest.mark.parametrize("nports", [1, 2, 4, 8])
def test_product_with_input_is_identity(nports):
    rng = np.random.default_rng(1234)
    shape = (5, nports, nports)
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    # diagonal shift keeps the matrices well conditioned
    z = z + 10 * nports * np.eye(nports)
    y = np.asarray(z2y(z))
    identity = np.broadcast_to(np.eye(nports), shape)  # y = z^-1, so z*y = y*z = I
    assert y.shape == shape
    np.testing.assert_allclose(z @ y, identity, rtol=0, atol=1e-10)
    np.testing.assert_allclose(y @ z, identity, rtol=0, atol=1e-10)


def test_applying_twice_returns_original():
    z = np.array([[[50 + 5j, 10 - 2j], [7 + 1j, 75 - 20j]]])
    # (z^-1)^-1 = z
    _assert_close(z2y(z2y(z)), z)

# LOOKS WRONG: "See Also" under z2y lists z2y itself, I would expect only other conversion functions, since a self-reference points the reader nowhere.
# NOT SETTLED: the array shape of z is not stated; should it be (nfreqs, nports, nports) only (assumed by these tests), or is a single (nports, nports) matrix also accepted?
