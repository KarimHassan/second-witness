import numpy as np
import pytest

import control as ct
from control.canonical import observable_form


# Second-order system used in several tests:
#   A = [[0, 1], [-2, -3]], B = [1, 4]^T, C = [1, 2]
#   det(sI - A) = s^2 + 3s + 2, so a1 = 3, a2 = 2
#   C adj(sI - A) B = 9s + 3, so b1 = 9, b2 = 3
#   Ox = [C; CA] = [[1, 2], [-4, -5]]
#   Oz = [[1, 0], [-3, 1]], inv(Oz) = [[1, 0], [3, 1]]
#   T = inv(Oz) Ox = [[1, 2], [-1, 1]]
A2 = np.array([[0.0, 1.0], [-2.0, -3.0]])
B2 = np.array([[1.0], [4.0]])
C2 = np.array([[1.0, 2.0]])


def make_sys(A=A2, B=B2, C=C2, D=0.0):
    return ct.ss(A, B, C, [[D]])


def assert_scaled(got, expected, zero_tol=0.0):
    """Relative comparison for nonzero entries; bounded roundoff for zeros."""
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    nonzero = expected != 0
    np.testing.assert_allclose(got[nonzero], expected[nonzero], rtol=1e-6)
    assert np.all(np.abs(got[~nonzero]) <= zero_tol)


def test_returns_statespace_and_real_square_transform():
    zsys, T = observable_form(make_sys())
    assert isinstance(zsys, ct.StateSpace)
    assert isinstance(T, np.ndarray)
    assert T.shape == (2, 2)
    assert np.isrealobj(T)


def test_second_order_matrices_and_transform():
    zsys, T = observable_form(make_sys(D=7.0))
    # first column is [-a1, -a2] = [-3, -2]
    np.testing.assert_allclose(zsys.A, [[-3, 1], [-2, 0]], atol=1e-10)
    # [b1, b2] = [9, 3]
    np.testing.assert_allclose(zsys.B, [[9], [3]], atol=1e-10)
    np.testing.assert_allclose(zsys.C, [[1, 0]], atol=1e-10)
    # feedthrough is unaffected by a state transformation
    np.testing.assert_allclose(zsys.D, [[7]], atol=1e-10)
    # T = [[1, 2], [3*1 - 4, 3*2 - 5]]
    np.testing.assert_allclose(T, [[1, 2], [-1, 1]], atol=1e-10)


def test_third_order_matrices_and_transform():
    A = [[1, 2, 0], [0, 1, 1], [1, 0, 2]]
    B = [[1], [0], [1]]
    C = [[1, 0, 0]]
    zsys, T = observable_form(ct.ss(A, B, C, [[0]]))
    # det(sI - A) = (s-1)^2 (s-2) - 2 = s^3 - 4s^2 + 5s - 4
    np.testing.assert_allclose(
        zsys.A, [[4, 1, 0], [-5, 0, 1], [4, 0, 0]], atol=1e-9)
    # h = CB, CAB, CA^2B = 1, 1, 3
    # b1 = 1, b2 = 1 - 4*1 = -3, b3 = 3 - 4*1 + 5*1 = 4
    np.testing.assert_allclose(zsys.B, [[1], [-3], [4]], atol=1e-9)
    np.testing.assert_allclose(zsys.C, [[1, 0, 0]], atol=1e-9)
    # Ox = [[1,0,0],[1,2,0],[1,4,2]]
    # inv(Oz) = [[1,0,0],[-4,1,0],[5,-4,1]]
    # T = inv(Oz) Ox
    np.testing.assert_allclose(
        T, [[1, 0, 0], [-3, 2, 0], [2, -4, 2]], atol=1e-9)


def test_first_order():
    zsys, T = observable_form(ct.ss([[-2]], [[3]], [[4]], [[0]]))
    # z = 4x so that y = z; A = -2, B = 4*3 = 12
    np.testing.assert_allclose(zsys.A, [[-2]])
    np.testing.assert_allclose(zsys.B, [[12]])
    np.testing.assert_allclose(zsys.C, [[1]])
    np.testing.assert_allclose(T, [[4]])


def test_transform_relates_the_two_realizations():
    xsys = make_sys()
    zsys, T = observable_form(xsys)
    # z = T x implies Az T = T A, Bz = T B, Cz T = C
    np.testing.assert_allclose(zsys.A @ T, T @ xsys.A, atol=1e-10)
    np.testing.assert_allclose(zsys.B, T @ xsys.B, atol=1e-10)
    np.testing.assert_allclose(zsys.C @ T, xsys.C, atol=1e-10)


def test_docstring_example():
    zsys, T = observable_form(ct.tf2ss([1], [1, 3, 2]))
    np.testing.assert_allclose(zsys.C, [[1, 0]], atol=1e-10)
    # 1/(s^2 + 3s + 2): a = [3, 2], b = [0, 1]
    np.testing.assert_allclose(zsys.A, [[-3, 1], [-2, 0]], atol=1e-10)
    np.testing.assert_allclose(zsys.B, [[0], [1]], atol=1e-10)


def test_input_system_is_not_modified():
    xsys = make_sys()
    observable_form(xsys)
    np.testing.assert_array_equal(xsys.A, A2)
    np.testing.assert_array_equal(xsys.B, B2)
    np.testing.assert_array_equal(xsys.C, C2)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scaled_input_matrix(scale):
    zsys, T = observable_form(make_sys(B=B2 * scale))
    # Bz is linear in B: [9, 3] * scale
    assert_scaled(zsys.B, [[9 * scale], [3 * scale]])
    # A and C do not change, so neither does T
    assert_scaled(T, [[1, 2], [-1, 1]])
    assert_scaled(zsys.A, [[-3, 1], [-2, 0]], zero_tol=1e-9)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scaled_output_matrix(scale):
    zsys, T = observable_form(make_sys(C=C2 * scale))
    # Cz is normalized to [1, 0], so T and Bz carry the factor
    assert_scaled(T, [[scale, 2 * scale], [-scale, scale]])
    assert_scaled(zsys.B, [[9 * scale], [3 * scale]])
    assert_scaled(zsys.C, [[1, 0]], zero_tol=1e-9)
    assert_scaled(zsys.A, [[-3, 1], [-2, 0]], zero_tol=1e-9)


@pytest.mark.parametrize("k", [1e-6, 1e6])
def test_scaled_time_units(k):
    zsys, T = observable_form(make_sys(A=A2 * k))
    # a1 = 3k, a2 = 2k^2 (2e-12 or 2e12)
    assert_scaled(zsys.A, [[-3 * k, 1], [-2 * k**2, 0]], zero_tol=1e-9 * k)
    # b1 = CB = 9; b2 = k*CAB + a1*CB = k*(-24) + 3k*9 = 3k
    assert_scaled(zsys.B, [[9], [3 * k]])
    # second row of T = a1*C + k*CA = k*([3, 6] + [-4, -5]) = k*[-1, 1]
    assert_scaled(T, [[1, 2], [-k, k]])
    assert_scaled(zsys.C, [[1, 0]], zero_tol=1e-9)


def test_second_call_after_changing_input_matrix():
    xsys = make_sys()
    observable_form(xsys)
    xsys.B = np.array([[2.0], [1.0]])
    zsys, T = observable_form(xsys)
    # b1 = CB = 1*2 + 2*1 = 4
    # b2 = CAB + 3*CB = (-4*2 - 5*1) + 12 = -1
    np.testing.assert_allclose(zsys.B, [[4], [-1]], atol=1e-10)
    np.testing.assert_allclose(T, [[1, 2], [-1, 1]], atol=1e-10)


def test_second_call_after_changing_output_matrix():
    xsys = make_sys()
    observable_form(xsys)
    xsys.C = np.array([[1.0, 0.0]])
    zsys, T = observable_form(xsys)
    # Ox = I, so T = inv(Oz) = [[1, 0], [3, 1]]
    np.testing.assert_allclose(T, [[1, 0], [3, 1]], atol=1e-10)
    # TB = [1, 3*1 + 4] = [1, 7]
    np.testing.assert_allclose(zsys.B, [[1], [7]], atol=1e-10)
    np.testing.assert_allclose(zsys.A, [[-3, 1], [-2, 0]], atol=1e-10)

# NOT SETTLED: The docstring does not define the layout of A; these tests assume coefficients -a_i in the first column, ones on the superdiagonal and C = [1, 0, ...]. Is that the intended convention?
# NOT SETTLED: The docstring does not say whether multi-input or multi-output systems are accepted; should they be, and if so, which canonical form is returned?
