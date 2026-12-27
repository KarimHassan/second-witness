import numpy as np
import pytest
from scipy.optimize import LinearConstraint

import control as ct
from control.optimal import disturbance_range_constraint


def make_sys(ndist, nstates=3):
    """Discrete-time system in which every input is a disturbance."""
    A = 0.5 * np.eye(nstates)
    B = np.ones((nstates, ndist))
    C = np.ones((1, nstates))
    D = np.zeros((1, ndist))
    return ct.ss(A, B, C, D, dt=True)


def check_constraint(result, lb, ub):
    assert isinstance(result, tuple)
    assert len(result) == 4  # type, matrix, lower bound, upper bound
    ctype, matrix, got_lb, got_ub = result
    assert ctype is LinearConstraint

    # The bounds apply to the disturbances themselves, so they are unscaled
    np.testing.assert_allclose(got_lb, lb, rtol=1e-6)
    np.testing.assert_allclose(got_ub, ub, rtol=1e-6)

    # One row per disturbance, each picking out exactly that one quantity
    matrix = np.asarray(matrix)
    assert matrix.ndim == 2
    assert matrix.shape[0] == len(lb)
    assert np.all((matrix == 0) | (matrix == 1))
    np.testing.assert_array_equal(matrix.sum(axis=1), np.ones(len(lb)))
    columns = np.argmax(matrix, axis=1)
    # Disturbances form one vector, kept in the order of the bounds
    np.testing.assert_array_equal(np.diff(columns), np.ones(len(lb) - 1))


def test_single_disturbance():
    lb = np.array([-1.0])  # given lower bound
    ub = np.array([2.0])   # given upper bound
    check_constraint(disturbance_range_constraint(make_sys(1), lb, ub), lb, ub)


def test_several_asymmetric_disturbances():
    lb = np.array([-1.0, -2.5, 0.5])  # given lower bounds
    ub = np.array([3.0, -0.5, 4.0])   # given upper bounds
    check_constraint(disturbance_range_constraint(make_sys(3), lb, ub), lb, ub)


def test_very_small_bounds():
    lb = np.array([-1e-12, -3e-12])  # -1 and -3, in units 1e12 times larger
    ub = np.array([2e-12, 5e-12])    # 2 and 5, in units 1e12 times larger
    check_constraint(disturbance_range_constraint(make_sys(2), lb, ub), lb, ub)


def test_very_large_bounds():
    lb = np.array([-1e12, -3e12])  # -1 and -3, times 1e12
    ub = np.array([2e12, 5e12])    # 2 and 5, times 1e12
    check_constraint(disturbance_range_constraint(make_sys(2), lb, ub), lb, ub)


def test_second_call_with_new_bounds():
    sys = make_sys(2)
    lb1 = np.array([-1.0, -2.0])
    ub1 = np.array([1.0, 2.0])
    first = disturbance_range_constraint(sys, lb1, ub1)

    lb2 = np.array([-4.0, -2.0])  # first lower bound changed: -1 -> -4
    ub2 = np.array([1.0, 7.0])    # second upper bound changed: 2 -> 7
    second = disturbance_range_constraint(sys, lb2, ub2)

    check_constraint(second, lb2, ub2)
    check_constraint(first, lb1, ub1)  # earlier result is unaffected


# NOT SETTLED: which inputs of sys are disturbances when it also has control inputs, and should len(lb) equal sys.ninputs or only the number of disturbance inputs?
# NOT SETTLED: which variable vector the constraint acts on is not stated, so what are the order and number of columns of the constraint matrix (states, noise, disturbances)?
