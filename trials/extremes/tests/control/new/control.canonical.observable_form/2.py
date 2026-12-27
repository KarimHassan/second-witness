import numpy as np
import pytest
import control as ct

from control.canonical import observable_form


def check(got, expected, zero_tol=None):
    """Relative comparison for nonzero entries; bounded residue for zeros."""
    got = np.asarray(got, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    nz = expected != 0
    np.testing.assert_allclose(got[nz], expected[nz], rtol=1e-6, atol=0)
    if zero_tol is None:
        zero_tol = 1e-9 * np.max(np.abs(expected))
    assert np.all(np.abs(got[~nz]) <= zero_tol)


def second_order(b_scale=1.0, c_scale=1.0):
    return ct.ss([[-1, 0], [0, -2]],
                 [[b_scale], [b_scale]],
                 [[c_scale, c_scale]],
                 0)


def test_documented_example():
    zsys, T = observable_form(ct.tf2ss([1], [1, 3, 2]))
    # den s^2 + 3s + 2: first column is [-3, -2]; num 0*s + 1: B = [0, 1]
    check(zsys.A, [[-3, 1], [-2, 0]])
    check(zsys.B, [[0], [1]])
    check(zsys.C, [[1, 0]])
    check(zsys.D, [[0]], zero_tol=1e-12)
    assert np.shape(T) == (2, 2)


def test_second_order_matrices_and_transformation():
    zsys, T = observable_form(second_order())
    # 1/(s+1) + 1/(s+2) = (2s + 3)/(s^2 + 3s + 2)
    check(zsys.A, [[-3, 1], [-2, 0]])
    check(zsys.B, [[2], [3]])
    check(zsys.C, [[1, 0]])
    check(zsys.D, [[0]], zero_tol=1e-12)
    # T = inv([[1, 0], [-3, 1]]) @ [[1, 1], [-1, -2]]
    #   = [[1, 0], [3, 1]] @ [[1, 1], [-1, -2]] = [[1, 1], [2, 1]]
    check(T, [[1, 1], [2, 1]])


def test_third_order_with_feedthrough():
    xsys = ct.ss(np.diag([-1.0, -2.0, -3.0]), [[1], [1], [1]],
                 [[1, 1, 1]], [[5]])
    zsys, T = observable_form(xsys)
    # den (s+1)(s+2)(s+3) = s^3 + 6s^2 + 11s + 6
    check(zsys.A, [[-6, 1, 0], [-11, 0, 1], [-6, 0, 0]], zero_tol=1e-8)
    # num (s^2+5s+6) + (s^2+4s+3) + (s^2+3s+2) = 3s^2 + 12s + 11
    check(zsys.B, [[3], [12], [11]])
    check(zsys.C, [[1, 0, 0]], zero_tol=1e-9)
    check(zsys.D, [[5]])
    # T = [[1,0,0],[6,1,0],[11,6,1]] @ [[1,1,1],[-1,-2,-3],[1,4,9]]
    check(T, [[1, 1, 1], [5, 4, 3], [6, 3, 2]])


def test_first_order():
    zsys, T = observable_form(ct.ss([[-4]], [[3]], [[2]], [[7]]))
    # z = c*x = 2x, so A = -4, B = 2*3 = 6, C = 1, D = 7, T = 2
    check(zsys.A, [[-4]])
    check(zsys.B, [[6]])
    check(zsys.C, [[1]])
    check(zsys.D, [[7]])
    check(T, [[2]])


def test_similarity_relations_dense_system():
    A = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 1.0], [3.0, 0.0, -2.0]])
    B = np.array([[1.0], [0.0], [2.0]])
    C = np.array([[1.0, 1.0, 0.0]])
    zsys, T = observable_form(ct.ss(A, B, C, 0))
    np.testing.assert_allclose(zsys.A @ T, T @ A, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(zsys.B, T @ B, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(zsys.C @ T, C, rtol=1e-8, atol=1e-8)


def test_input_system_not_modified():
    xsys = second_order()
    observable_form(xsys)
    np.testing.assert_array_equal(xsys.A, [[-1, 0], [0, -2]])
    np.testing.assert_array_equal(xsys.B, [[1], [1]])
    np.testing.assert_array_equal(xsys.C, [[1, 1]])
    np.testing.assert_array_equal(xsys.D, [[0]])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_input_units_scaled(scale):
    zsys, T = observable_form(second_order(b_scale=scale))
    check(zsys.A, [[-3, 1], [-2, 0]])
    # numerator scales with B: [2*scale, 3*scale]
    check(zsys.B, [[2 * scale], [3 * scale]])
    check(zsys.C, [[1, 0]])
    # T depends only on A and C
    check(T, [[1, 1], [2, 1]])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_output_units_scaled(scale):
    zsys, T = observable_form(second_order(c_scale=scale))
    check(zsys.A, [[-3, 1], [-2, 0]])
    # numerator scales with C: [2*scale, 3*scale]
    check(zsys.B, [[2 * scale], [3 * scale]])
    check(zsys.C, [[1, 0]])
    # T scales with C
    check(T, [[scale, scale], [2 * scale, scale]])


@pytest.mark.parametrize("k", [1e-6, 1e6])
def test_time_units_scaled(k):
    xsys = ct.ss([[-k, 0], [0, -2 * k]], [[1], [1]], [[1, 1]], 0)
    zsys, T = observable_form(xsys)
    # den s^2 + 3k s + 2k^2; num 2s + 3k
    check(zsys.A, [[-3 * k, 1], [-2 * k**2, 0]], zero_tol=1e-8 * k)
    check(zsys.B, [[2], [3 * k]])
    check(zsys.C, [[1, 0]], zero_tol=1e-9)
    # T = [[1, 0], [3k, 1]] @ [[1, 1], [-k, -2k]] = [[1, 1], [2k, k]]
    check(T, [[1, 1], [2 * k, k]])


def test_second_call_with_changed_input_matrix():
    xsys = second_order()
    first, T1 = observable_form(xsys)
    changed = ct.ss(xsys.A, [[1], [2]], xsys.C, xsys.D)
    second, T2 = observable_form(changed)
    # (s+2) + 2(s+1) = 3s + 4
    check(second.B, [[3], [4]])
    check(second.A, [[-3, 1], [-2, 0]])
    check(T2, [[1, 1], [2, 1]])
    # the earlier result is unaffected
    check(first.B, [[2], [3]])
    check(T1, [[1, 1], [2, 1]])
