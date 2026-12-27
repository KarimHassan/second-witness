import numpy as np
import pytest
import scipy.optimize

import control as ct
from control.optimal import disturbance_range_constraint


def make_sys(nstates=2, ninputs=3):
    A = -np.eye(nstates)
    B = np.ones((nstates, ninputs))
    C = np.ones((1, nstates))
    D = np.zeros((1, ninputs))
    return ct.ss(A, B, C, D)


def test_returns_four_element_linear_constraint_tuple():
    result = disturbance_range_constraint(
        make_sys(), np.array([-1.0, -2.0]), np.array([3.0, 4.0]))
    assert isinstance(result, tuple)
    # type, matrix, lower bound, upper bound = 4 entries
    assert len(result) == 4
    assert result[0] is scipy.optimize.LinearConstraint


def test_bounds_are_the_ones_given():
    lb = np.array([-1.0, -2.0])
    ub = np.array([3.0, 4.0])
    _, _, got_lb, got_ub = disturbance_range_constraint(make_sys(), lb, ub)
    # bounds are passed through unchanged, in the same order
    np.testing.assert_array_equal(got_lb, [-1.0, -2.0])
    np.testing.assert_array_equal(got_ub, [3.0, 4.0])


@pytest.mark.parametrize("ndist", [1, 2, 3])
def test_matrix_picks_one_distinct_variable_per_disturbance(ndist):
    lb = -np.arange(1.0, ndist + 1)
    ub = np.arange(1.0, ndist + 1)
    A = np.asarray(disturbance_range_constraint(make_sys(), lb, ub)[1])
    assert A.ndim == 2
    # one row for each bounded disturbance
    assert A.shape[0] == ndist
    # a bound on a disturbance itself: entries are only 0 or 1
    assert np.all((A == 0) | (A == 1))
    # each row selects exactly one variable: row sum = 1
    np.testing.assert_array_equal(A.sum(axis=1), np.ones(ndist))
    # no variable is selected twice: each column sum is at most 1
    assert np.all(A.sum(axis=0) <= 1)


@pytest.mark.parametrize("w, inside", [
    ([0.0, 0.0], True),    # -1 <= 0 <= 3 and -2 <= 0 <= 4
    ([2.5, -1.5], True),   # -1 <= 2.5 <= 3 and -2 <= -1.5 <= 4
    ([3.5, 0.0], False),   # 3.5 > 3
    ([-1.5, 0.0], False),  # -1.5 < -1
    ([0.0, 4.5], False),   # 4.5 > 4
    ([0.0, -2.5], False),  # -2.5 < -2
])
def test_constraint_accepts_only_disturbances_within_range(w, inside):
    ctype, A, lb, ub = disturbance_range_constraint(
        make_sys(), np.array([-1.0, -2.0]), np.array([3.0, 4.0]))
    A = np.asarray(A)
    # place w[i] in the variable selected by row i; all others are zero
    z = A.T @ np.array(w)
    value = ctype(A, lb, ub).A @ z
    satisfied = bool(np.all(value >= lb) and np.all(value <= ub))
    assert satisfied is inside

# NOT SETTLED: the documentation does not define the vector the constraint matrix multiplies; in what order are states, inputs and disturbances stacked, and how wide is the matrix?
# NOT SETTLED: the documentation does not say which inputs of sys are disturbances; are they the last len(lb) inputs, or identified some other way?
