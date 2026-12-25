import numpy as np
import pytest

from skrf.network import reciprocity


def test_two_port_real_values():
    s = np.array([[[0.1, 0.2],
                   [0.7, 0.4]]], dtype=complex)
    # diagonal: |0.1 - 0.1| = 0, |0.4 - 0.4| = 0
    # (0,1): |0.2 - 0.7| = 0.5
    # (1,0): |0.7 - 0.2| = 0.5
    expected = np.array([[[0.0, 0.5],
                          [0.5, 0.0]]])
    np.testing.assert_allclose(reciprocity(s), expected, atol=1e-12)


def test_two_port_complex_difference_is_magnitude():
    s = np.array([[[0.5 + 0.5j, 4 + 5j],
                   [1 + 1j, -0.3j]]])
    # (0,1): |(4+5j) - (1+1j)| = |3+4j| = 5
    # (1,0): |(1+1j) - (4+5j)| = |-3-4j| = 5
    # diagonal: z - z = 0
    expected = np.array([[[0.0, 5.0],
                          [5.0, 0.0]]])
    result = reciprocity(s)
    assert np.isrealobj(result)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_difference_of_magnitudes_is_not_used():
    s = np.array([[[0, 1],
                   [1j, 0]]], dtype=complex)
    # |1 - 1j| = sqrt(1 + 1) = sqrt(2), although |1| - |1j| = 0
    expected = np.array([[[0.0, np.sqrt(2)],
                          [np.sqrt(2), 0.0]]])
    np.testing.assert_allclose(reciprocity(s), expected, atol=1e-12)


def test_plain_transpose_not_conjugate_transpose():
    s = np.array([[[2j, 1 + 1j],
                   [1 + 1j, -3j]]])
    # S equals S^T, so every entry of |S - S^T| is 0
    # (a conjugate transpose would give |2j - (-2j)| = 4 at (0,0))
    np.testing.assert_allclose(reciprocity(s), np.zeros((1, 2, 2)), atol=1e-12)


def test_three_port():
    s = np.array([[[1, 2, 3],
                   [5, 1, 4],
                   [9, 12, 1]]], dtype=complex)
    # (0,1) and (1,0): |2 - 5| = 3
    # (0,2) and (2,0): |3 - 9| = 6
    # (1,2) and (2,1): |4 - 12| = 8
    # diagonal: 0
    expected = np.array([[[0, 3, 6],
                          [3, 0, 8],
                          [6, 8, 0]]], dtype=float)
    result = reciprocity(s)
    assert result.shape == (1, 3, 3)
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("nports", [2, 3])
def test_each_frequency_is_treated_independently(nports):
    nfreq = nports  # equal sizes would hide a wrong-axis transpose from a shape check
    s = np.zeros((nfreq, nports, nports), dtype=complex)
    expected = np.zeros((nfreq, nports, nports))
    for f in range(nfreq):
        s[f, 0, 1] = 10 * (f + 1)
        s[f, 1, 0] = 1
        # |10(f+1) - 1| = 10f + 9, at both (0,1) and (1,0)
        expected[f, 0, 1] = 10 * f + 9
        expected[f, 1, 0] = 10 * f + 9
    np.testing.assert_allclose(reciprocity(s), expected, atol=1e-12)


@pytest.mark.parametrize("shape", [(1, 2, 2), (5, 2, 2), (2, 4, 4), (7, 3, 3)])
def test_random_matrices_elementwise(shape):
    rng = np.random.default_rng(0)
    s = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    expected = np.empty(shape)
    for f in range(shape[0]):
        for i in range(shape[1]):
            for j in range(shape[2]):
                # definition applied entry by entry: |S[f,i,j] - S[f,j,i]|
                expected[f, i, j] = abs(s[f, i, j] - s[f, j, i])
    result = reciprocity(s)
    assert result.shape == shape
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_one_port_is_always_reciprocal():
    s = np.array([[[0.3 + 0.4j]], [[-1j]]])
    # a 1x1 matrix equals its transpose, so |S - S^T| = 0
    np.testing.assert_allclose(reciprocity(s), np.zeros((2, 1, 1)), atol=1e-12)


# LOOKS WRONG: "for two port this is |S - S^T|", I would expect this formula to be stated for any n-port, because the summary says multi-port and the shape is fxnxn.
