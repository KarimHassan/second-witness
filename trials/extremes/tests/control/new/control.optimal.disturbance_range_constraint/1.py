import numpy as np
import pytest
import scipy.optimize as opt

import control as ct
from control.optimal import disturbance_range_constraint


def make_sys(ndist):
    # Discrete-time system with 4 states, `ndist` inputs and 1 output
    A = 0.5 * np.eye(4)
    B = np.ones((4, ndist))
    C = np.ones((1, 4))
    D = np.zeros((1, ndist))
    return ct.ss(A, B, C, D, dt=1)


def check_bounds(constraint, lb, ub):
    np.testing.assert_allclose(
        np.ravel(constraint[-2]), lb, rtol=1e-6, atol=0)
    np.testing.assert_allclose(
        np.ravel(constraint[-1]), ub, rtol=1e-6, atol=0)


def test_returns_tuple_with_linear_constraint_type():
    constraint = disturbance_range_constraint(
        make_sys(2), np.array([-1.0, -2.0]), np.array([3.0, 4.0]))
    assert isinstance(constraint, tuple)
    # A range on the disturbances is linear: (type, matrix, lb, ub)
    assert constraint[0] is opt.LinearConstraint
    assert len(constraint) == 4


@pytest.mark.parametrize("lb, ub", [
    ([-0.5], [0.5]),
    ([-1.0, -2.0], [3.0, 4.0]),
    ([0.1, -5.0, 2.0], [0.2, -4.0, 7.0]),
])
def test_bounds_are_passed_through(lb, ub):
    lb, ub = np.array(lb), np.array(ub)
    constraint = disturbance_range_constraint(make_sys(lb.size), lb, ub)
    # Expected bounds are the given bounds, with no scaling or offset
    check_bounds(constraint, lb, ub)


@pytest.mark.parametrize("ndist", [1, 2, 3])
def test_matrix_selects_each_disturbance_once(ndist):
    constraint = disturbance_range_constraint(
        make_sys(ndist), -np.ones(ndist), np.ones(ndist))
    matrix = np.atleast_2d(constraint[1])
    # One row for each disturbance
    assert matrix.shape[0] == ndist
    # Each entry is either 0 (not selected) or 1 (selected)
    assert np.all((matrix == 0) | (matrix == 1))
    # Each row picks one distinct variable, so matrix @ matrix.T = identity
    np.testing.assert_array_equal(matrix @ matrix.T, np.eye(ndist))


def test_parameters_build_a_scipy_constraint():
    constraint = disturbance_range_constraint(
        make_sys(2), np.array([-1.0, -2.0]), np.array([3.0, 4.0]))
    built = constraint[0](*constraint[1:])
    np.testing.assert_allclose(built.lb, [-1.0, -2.0], rtol=1e-6)
    np.testing.assert_allclose(built.ub, [3.0, 4.0], rtol=1e-6)


def test_very_small_bounds():
    lb = np.array([-1e-12, -2.5e-12])
    ub = np.array([3e-12, 4e-12])
    constraint = disturbance_range_constraint(make_sys(2), lb, ub)
    # lb = [-1, -2.5] * 1e-12, ub = [3, 4] * 1e-12, unchanged
    check_bounds(constraint, [-1e-12, -2.5e-12], [3e-12, 4e-12])


def test_very_large_bounds():
    lb = np.array([-1e12, -2.5e12])
    ub = np.array([3e12, 4e12])
    constraint = disturbance_range_constraint(make_sys(2), lb, ub)
    # lb = [-1, -2.5] * 1e12, ub = [3, 4] * 1e12, unchanged
    check_bounds(constraint, [-1e12, -2.5e12], [3e12, 4e12])


def test_second_call_with_new_bounds():
    sys = make_sys(2)
    first = disturbance_range_constraint(
        sys, np.array([-1.0, -2.0]), np.array([3.0, 4.0]))
    second = disturbance_range_constraint(
        sys, np.array([-10.0, -20.0]), np.array([30.0, 40.0]))
    # The second result uses only the second bounds
    check_bounds(second, [-10.0, -20.0], [30.0, 40.0])
    # The first result is not changed by the second call
    check_bounds(first, [-1.0, -2.0], [3.0, 4.0])
    # The same system gives the same selection matrix
    np.testing.assert_array_equal(first[1], second[1])


# NOT SETTLED: which signals of `sys` count as disturbances and where they sit in the constrained variable vector (column count and order of the matrix), so should the documentation state this layout?
