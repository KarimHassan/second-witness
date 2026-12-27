import numpy as np
import pytest
import control as ct

from control.canonical import observable_form


def _obsv(A, C):
    n = A.shape[0]
    return np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(n)])


def _third_order():
    # G(s) = 1/(s+1) + 1/(s+2) + 1/(s+3)
    #      = (3s^2 + 12s + 11) / (s^3 + 6s^2 + 11s + 6)
    return ct.ss(np.diag([-1.0, -2.0, -3.0]),
                 [[1.0], [1.0], [1.0]],
                 [[1.0, 1.0, 1.0]],
                 [[0.0]])


def _dense_system():
    return ct.ss([[1.0, 2.0, 0.0], [0.0, -1.0, 1.0], [3.0, 0.0, -2.0]],
                 [[1.0], [0.0], [2.0]],
                 [[1.0, 1.0, 0.0]],
                 [[4.0]])


def test_returns_state_space_and_real_square_transform():
    zsys, T = observable_form(_third_order())
    assert isinstance(zsys, ct.StateSpace)
    assert isinstance(T, np.ndarray)
    assert T.shape == (3, 3)
    assert np.isrealobj(T)
    assert (zsys.nstates, zsys.ninputs, zsys.noutputs) == (3, 1, 1)


def test_documented_example_output_matrix():
    Gs = ct.tf2ss([1], [1, 3, 2])
    Gc, T = observable_form(Gs)
    # Stated in the docstring example: C = [1, 0]
    np.testing.assert_allclose(Gc.C, [[1.0, 0.0]], atol=1e-10)


@pytest.mark.parametrize("make", [_third_order, _dense_system])
def test_transform_relates_the_two_systems(make):
    xsys = make()
    zsys, T = observable_form(xsys)
    # z = T x  =>  Az T = T A,  Bz = T B,  Cz T = C,  Dz = D
    np.testing.assert_allclose(zsys.A @ T, T @ xsys.A, atol=1e-8)
    np.testing.assert_allclose(zsys.B, T @ xsys.B, atol=1e-8)
    np.testing.assert_allclose(zsys.C @ T, xsys.C, atol=1e-8)
    np.testing.assert_allclose(zsys.D, xsys.D, atol=1e-12)
    assert np.linalg.matrix_rank(T) == xsys.nstates


@pytest.mark.parametrize("make", [_third_order, _dense_system])
def test_canonical_structure(make):
    zsys, _ = observable_form(make())
    np.testing.assert_allclose(zsys.C, [[1.0, 0.0, 0.0]], atol=1e-8)
    # Ones on the superdiagonal make the observability matrix
    # lower triangular with a unit diagonal.
    np.testing.assert_allclose(np.diag(zsys.A, 1), [1.0, 1.0], atol=1e-8)
    O = _obsv(zsys.A, zsys.C)
    np.testing.assert_allclose(np.triu(O), np.eye(3), atol=1e-8)


def test_third_order_matches_a_canonical_realization():
    zsys, T = observable_form(_third_order())
    # Two layouts share C = [1, 0, 0]; accept either, but consistently.
    # Coefficients in first column:
    #   denominator s^3 + 6s^2 + 11s + 6 -> column [-6, -11, -6]
    #   B = numerator coefficients [3, 12, 11]
    #   T rows: C = [1, 1, 1]
    #           C(A + 6I) = [-1+6, -2+6, -3+6] = [5, 4, 3]
    #           C(A^2 + 6A + 11I) = [1-6+11, 4-12+11, 9-18+11] = [6, 3, 2]
    first_column = (
        np.array([[-6, 1, 0], [-11, 0, 1], [-6, 0, 0]]),
        np.array([[3], [12], [11]]),
        np.array([[1, 1, 1], [5, 4, 3], [6, 3, 2]]))
    # Coefficients in last row:
    #   B = [CB, CAB, CA^2B] = [1+1+1, -1-2-3, 1+4+9] = [3, -6, 14]
    #   T = [C; CA; CA^2]
    last_row = (
        np.array([[0, 1, 0], [0, 0, 1], [-6, -11, -6]]),
        np.array([[3], [-6], [14]]),
        np.array([[1, 1, 1], [-1, -2, -3], [1, 4, 9]]))
    assert any(
        all(np.allclose(got, want, atol=1e-8)
            for got, want in zip((zsys.A, zsys.B, T), form))
        for form in (first_column, last_row))


def test_first_order_exact_values():
    xsys = ct.ss([[-2.0]], [[3.0]], [[5.0]], [[7.0]])
    zsys, T = observable_form(xsys)
    # Cz = 1 and Cz T = C  =>  T = 5
    np.testing.assert_allclose(T, [[5.0]])
    # Az = 5 * (-2) / 5 = -2
    np.testing.assert_allclose(zsys.A, [[-2.0]])
    # Bz = 5 * 3 = 15
    np.testing.assert_allclose(zsys.B, [[15.0]])
    np.testing.assert_allclose(zsys.C, [[1.0]])
    np.testing.assert_allclose(zsys.D, [[7.0]])


@pytest.mark.parametrize("s", [0.5, 1j, 2.0 + 3j])
def test_transfer_function_preserved(s):
    zsys, _ = observable_form(_third_order())
    # G(s) = 1/(s+1) + 1/(s+2) + 1/(s+3)
    expected = 1 / (s + 1) + 1 / (s + 2) + 1 / (s + 3)
    n = zsys.nstates
    got = zsys.C @ np.linalg.solve(s * np.eye(n) - zsys.A, zsys.B) + zsys.D
    np.testing.assert_allclose(got, [[expected]], rtol=1e-8)


def test_discrete_time_base_preserved():
    xsys = ct.ss([[0.5, 1.0], [0.0, 0.2]], [[0.0], [1.0]],
                 [[1.0, 0.0]], [[0.0]], 0.1)
    zsys, _ = observable_form(xsys)
    assert zsys.dt == 0.1


def test_input_system_not_modified():
    xsys = _dense_system()
    before = [np.array(M, copy=True) for M in (xsys.A, xsys.B, xsys.C, xsys.D)]
    observable_form(xsys)
    for old, new in zip(before, (xsys.A, xsys.B, xsys.C, xsys.D)):
        np.testing.assert_array_equal(old, new)

# NOT SETTLED: "observable canonical form" with C = [1, 0, ...] can put the characteristic coefficients in the first column of A (observer form) or in the last row (observability form); which layout is meant?
