import numpy as np
import pytest

from skrf.network import passivity

# Tolerance allows for square roots of round-off residue (sqrt(1e-16) = 1e-8).
ATOL = 1e-7


def diagonals(result):
    return np.diagonal(result, axis1=1, axis2=2)


@pytest.mark.parametrize(
    "s11, expected",
    [
        (0.5 + 0j, 0.5),          # |0.5| = 0.5
        (-0.25 + 0j, 0.25),       # |-0.25| = 0.25
        (0.3 + 0.4j, 0.5),        # sqrt(0.09 + 0.16) = 0.5
        (-0.6j, 0.6),             # |-0.6j| = 0.6
        (1.0 + 0j, 1.0),          # |1| = 1, total reflection
        (1.2 - 1.6j, 2.0),        # sqrt(1.44 + 2.56) = 2, active device
    ],
)
def test_one_port_is_magnitude_of_s11(s11, expected):
    s = np.array([[[s11]]], dtype=complex)
    result = passivity(s)
    assert result.shape == (1, 1, 1)
    np.testing.assert_allclose(result, [[[expected]]], atol=ATOL)


def test_one_port_multiple_frequencies():
    s = np.array([[[0.1 + 0j]], [[0.6 + 0.8j]], [[-0.7j]]])
    # |0.1| = 0.1; sqrt(0.36 + 0.64) = 1; |-0.7j| = 0.7
    expected = np.array([[[0.1]], [[1.0]], [[0.7]]])
    result = passivity(s)
    assert result.shape == (3, 1, 1)
    np.testing.assert_allclose(result, expected, atol=ATOL)


def test_two_port_diagonals_follow_column_power():
    # S11 = 0.1, S12 = 0.2, S21 = 0.7, S22 = 0.4
    s = np.array([[[0.1, 0.2], [0.7, 0.4]]], dtype=complex)
    # port 1: sqrt(0.01 + 0.49) = sqrt(0.50)
    # port 2: sqrt(0.16 + 0.04) = sqrt(0.20)
    expected = np.array([[np.sqrt(0.50), np.sqrt(0.20)]])
    result = passivity(s)
    assert result.shape == (1, 2, 2)
    np.testing.assert_allclose(diagonals(result), expected, atol=ATOL)


def test_two_port_complex_entries_use_conjugate_transpose():
    s = np.array([[[0.3j, 0.1 + 0.1j], [0.4j, -0.5j]]])
    # port 1: sqrt(0.09 + 0.16) = 0.5
    # port 2: sqrt(0.25 + 0.02) = sqrt(0.27)
    expected = np.array([[0.5, np.sqrt(0.27)]])
    result = passivity(s)
    np.testing.assert_allclose(diagonals(result), expected, atol=ATOL)


@pytest.mark.parametrize("magnitude", [0.1, 0.5, 0.9])
def test_matched_attenuator_yields_attenuation(magnitude):
    s = np.array([[[0, magnitude], [magnitude, 0]]], dtype=complex)
    # S^H S = magnitude^2 * I, so the square root is magnitude * I
    expected = np.array([[[magnitude, 0], [0, magnitude]]])
    np.testing.assert_allclose(passivity(s), expected, atol=ATOL)


@pytest.mark.parametrize(
    "matrix",
    [
        [[0, 1], [1, 0]],                  # ideal through
        [[0, 1j], [1j, 0]],                # quarter-wave line
        [[0.6, 0.8j], [0.8j, 0.6]],        # 0.36 + 0.64 = 1, cross terms cancel
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],  # ideal circulator
    ],
)
def test_lossless_network_gives_identity(matrix):
    s = np.array([matrix], dtype=complex)
    n = s.shape[1]
    # unitary S: S^H S = I, and sqrt(I) = I
    expected = np.eye(n)[np.newaxis]
    result = passivity(s)
    assert result.shape == (1, n, n)
    np.testing.assert_allclose(result, expected, atol=ATOL)


def test_orthogonal_columns_give_diagonal_result():
    s = np.array([[[0.3, -0.8], [0.4, 0.6]]], dtype=complex)
    # column 1 power: 0.09 + 0.16 = 0.25, root 0.5
    # column 2 power: 0.64 + 0.36 = 1.00, root 1.0
    # cross term: 0.3*(-0.8) + 0.4*0.6 = 0
    expected = np.array([[[0.5, 0], [0, 1.0]]])
    np.testing.assert_allclose(passivity(s), expected, atol=ATOL)


def test_three_port_diagonals_sum_over_all_ports():
    s = np.array(
        [[[0.1, 0.2, 0.3],
          [0.4, 0.5, 0.1],
          [0.2, 0.3, 0.6]]],
        dtype=complex,
    )
    # port 1: 0.01 + 0.16 + 0.04 = 0.21
    # port 2: 0.04 + 0.25 + 0.09 = 0.38
    # port 3: 0.09 + 0.01 + 0.36 = 0.46
    expected = np.sqrt([[0.21, 0.38, 0.46]])
    result = passivity(s)
    assert result.shape == (1, 3, 3)
    np.testing.assert_allclose(diagonals(result), expected, atol=ATOL)


def test_each_frequency_is_computed_independently():
    s = np.array(
        [[[0, 0.5], [0.5, 0]],
         [[0.3, 0], [0, 0.7]],
         [[0, 1], [1, 0]]],
        dtype=complex,
    )
    # f0: 0.5 * I; f1: diag(0.3, 0.7); f2: I
    expected = np.array(
        [[[0.5, 0], [0, 0.5]],
         [[0.3, 0], [0, 0.7]],
         [[1.0, 0], [0, 1.0]]]
    )
    result = passivity(s)
    assert result.shape == (3, 2, 2)
    np.testing.assert_allclose(result, expected, atol=ATOL)


def test_input_is_not_modified():
    s = np.array([[[0.1, 0.2j], [0.7, 0.4]]], dtype=complex)
    original = s.copy()
    passivity(s)
    np.testing.assert_array_equal(s, original)

# LOOKS WRONG: "diagonals are equal to the total power received at all ports", I would expect the diagonals to be the square root of that normalized power (or the formulas to omit sqrt), because every formula takes sqrt and power is already |S|^2.
# LOOKS WRONG: the metric is "proportional to the amount of power lost", I would expect it to be described as a measure of the power not lost, because it is 1 for a lossless network and falls as loss increases.
# NOT SETTLED: "sqrt(S^H · S)" may mean an element-wise or a matrix square root, which differ when S^H S is not diagonal (the two-port formula matches element-wise on the diagonal); which is intended, and what should the off-diagonal entries be?
