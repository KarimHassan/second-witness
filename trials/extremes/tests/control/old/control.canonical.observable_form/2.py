import numpy as np
import pytest
import control as ct

from control.canonical import observable_form

# Transfer function (4s^2 + 5s + 6) / (s^3 + 6s^2 + 11s + 6) + 7.
# Two standard layouts both have C = [1, 0, 0], so either is accepted.

# Layout 1: denominator coefficients in the first column of A.
A_COL = np.array([[-6.0, 1.0, 0.0],
                  [-11.0, 0.0, 1.0],
                  [-6.0, 0.0, 0.0]])
# B holds the numerator coefficients.
B_COL = np.array([[4.0], [5.0], [6.0]])

# Layout 2: denominator coefficients in the last row of A.
A_ROW = np.array([[0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0],
                  [-6.0, -11.0, -6.0]])
# B holds the Markov parameters:
# h1 = 4
# h2 = 5 - 6*4 = -19
# h3 = 6 - 6*(-19) - 11*4 = 6 + 114 - 44 = 76
B_ROW = np.array([[4.0], [-19.0], [76.0]])

C_CAN = np.array([[1.0, 0.0, 0.0]])
D_CAN = np.array([[7.0]])

# Change of coordinates x = S z used to hide the canonical form.
# det(S) = 1*(1*1 - 0*1) - 2*(0*1 - 1*1) + 0 = 3, so S is invertible.
S = np.array([[1.0, 2.0, 0.0],
              [0.0, 1.0, 1.0],
              [1.0, 0.0, 1.0]])


def scrambled(A, B, dt=0):
    Sinv = np.linalg.inv(S)
    return ct.ss(S @ A @ Sinv, S @ B, C_CAN @ Sinv, D_CAN, dt)


def general_system():
    A = [[1.0, 2.0, 0.0], [0.0, -1.0, 3.0], [2.0, 0.0, -4.0]]
    B = [[1.0], [0.0], [2.0]]
    C = [[1.0, 1.0, 0.0]]
    D = [[0.5]]
    return ct.ss(A, B, C, D)


def test_returns_state_space_and_square_transform():
    zsys, T = observable_form(general_system())
    assert isinstance(zsys, ct.StateSpace)
    assert np.shape(T) == (3, 3)
    assert np.isrealobj(T)
    assert zsys.nstates == 3
    assert zsys.ninputs == 1
    assert zsys.noutputs == 1


def test_matrices_are_related_by_returned_transform():
    xsys = general_system()
    zsys, T = observable_form(xsys)
    # z = T x gives Az T = T A, Bz = T B, Cz T = C, Dz = D
    np.testing.assert_allclose(zsys.A @ T, T @ xsys.A, atol=1e-8)
    np.testing.assert_allclose(zsys.B, T @ xsys.B, atol=1e-8)
    np.testing.assert_allclose(zsys.C @ T, xsys.C, atol=1e-8)
    np.testing.assert_allclose(zsys.D, xsys.D, atol=1e-12)
    assert np.linalg.matrix_rank(T) == 3


def test_output_matrix_is_first_unit_vector():
    zsys, _ = observable_form(general_system())
    # As in the documented example: C = [1, 0, ...]
    np.testing.assert_allclose(zsys.C, [[1.0, 0.0, 0.0]], atol=1e-8)


def test_documented_example():
    xsys = ct.tf2ss([1], [1, 3, 2])
    zsys, T = observable_form(xsys)
    np.testing.assert_allclose(zsys.C, [[1.0, 0.0]], atol=1e-8)
    # 1/(s^2 + 3s + 2): h1 = 0, h2 = 1; numerator coefficients are also 0, 1
    np.testing.assert_allclose(zsys.B, [[0.0], [1.0]], atol=1e-8)
    np.testing.assert_allclose(zsys.D, [[0.0]], atol=1e-12)
    col = np.array([[-3.0, 1.0], [-2.0, 0.0]])
    row = np.array([[0.0, 1.0], [-2.0, -3.0]])
    assert (np.allclose(zsys.A, col, atol=1e-8)
            or np.allclose(zsys.A, row, atol=1e-8))
    np.testing.assert_allclose(zsys.A @ T, T @ xsys.A, atol=1e-8)


def test_recovers_known_canonical_form_and_transform():
    xsys = scrambled(A_COL, B_COL)
    zsys, T = observable_form(xsys)
    is_col = np.allclose(zsys.A, A_COL, atol=1e-7)
    is_row = np.allclose(zsys.A, A_ROW, atol=1e-7)
    assert is_col or is_row
    np.testing.assert_allclose(zsys.B, B_COL if is_col else B_ROW, atol=1e-7)
    np.testing.assert_allclose(zsys.C, C_CAN, atol=1e-8)
    np.testing.assert_allclose(zsys.D, D_CAN, atol=1e-12)
    # The system was built in layout 1 with x = S z, so there T = inv(S).
    # For layout 2, check the defining relations instead.
    if is_col:
        np.testing.assert_allclose(T, np.linalg.inv(S), atol=1e-7)
    else:
        np.testing.assert_allclose(zsys.B, T @ xsys.B, atol=1e-7)
        np.testing.assert_allclose(zsys.C @ T, xsys.C, atol=1e-7)


def test_first_order_system():
    zsys, T = observable_form(ct.ss([[-2.0]], [[3.0]], [[5.0]], [[1.0]]))
    # Cz = 1 and Cz T = 5, so T = 5; Bz = 5*3 = 15; Az = -2; Dz = 1
    np.testing.assert_allclose(T, [[5.0]])
    np.testing.assert_allclose(zsys.A, [[-2.0]])
    np.testing.assert_allclose(zsys.B, [[15.0]])
    np.testing.assert_allclose(zsys.C, [[1.0]])
    np.testing.assert_allclose(zsys.D, [[1.0]])


@pytest.mark.parametrize("s", [1j, 0.5 + 2j, 3.0])
def test_transfer_function_is_preserved(s):
    zsys, _ = observable_form(scrambled(A_COL, B_COL))
    G = zsys.C @ np.linalg.solve(s * np.eye(3) - zsys.A, zsys.B) + zsys.D
    # (4s^2 + 5s + 6) / (s^3 + 6s^2 + 11s + 6) + 7
    expected = (4*s**2 + 5*s + 6) / (s**3 + 6*s**2 + 11*s + 6) + 7
    np.testing.assert_allclose(G[0, 0], expected, rtol=1e-8)


def test_discrete_time_base_is_preserved():
    zsys, _ = observable_form(scrambled(A_COL, B_COL, dt=0.1))
    assert zsys.dt == 0.1


# NOT SETTLED: "observable canonical form" does not fix the layout of A and B (coefficients in the first column of A, or in the last row with C*A^k as rows of the identity), so which one is returned?
