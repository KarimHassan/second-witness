import numpy as np
import pytest
import scipy.optimize as sopt

import control as ct
from control.optimal import (
    OptimalEstimationProblem,
    disturbance_range_constraint,
    gaussian_likelihood_cost,
)


def make_system(ndist):
    # x[k+1] = 0.5 x[k] + u[k] + w[k],  y[k] = x[k]
    # Input 0 is the control; inputs 1..ndist are the disturbances.
    A = 0.5 * np.eye(ndist)
    Bu = np.zeros((ndist, 1))
    Bu[0, 0] = 1.0
    B = np.hstack([Bu, np.eye(ndist)])
    C = np.eye(ndist)
    D = np.zeros((ndist, 1 + ndist))
    return ct.ss(A, B, C, D, dt=True)


@pytest.mark.parametrize(
    "lb, ub",
    [
        (np.array([-0.2]), np.array([0.3])),
        (np.array([-0.2, -2.0]), np.array([0.3, 1.5])),
    ],
)
def test_returns_tuple_with_constraint_type_and_bounds(lb, ub):
    sys = make_system(lb.size)
    constraint = disturbance_range_constraint(sys, lb, ub)

    assert isinstance(constraint, tuple)
    # Constraint type, as used for trajectory constraints
    assert constraint[0] in (sopt.LinearConstraint, sopt.NonlinearConstraint)
    # Parameter values: (type, matrix or function, lower, upper)
    assert len(constraint) == 4
    np.testing.assert_allclose(constraint[2], lb)  # lower bound is lb itself
    np.testing.assert_allclose(constraint[3], ub)  # upper bound is ub itself


def estimate_disturbances(w_true, u, lb, ub):
    ndist, npts = w_true.shape
    sys = make_system(ndist)
    timepts = np.arange(npts)

    # Simulate the measurements from x[0] = 0
    x = np.zeros((ndist, npts))
    for k in range(npts - 1):
        x[:, k + 1] = 0.5 * x[:, k] + w_true[:, k]
        x[0, k + 1] += u[0, k]

    # Small measurement noise covariance, so the estimate follows the data
    cost = gaussian_likelihood_cost(sys, np.eye(ndist), 0.01 * np.eye(ndist))
    problem = OptimalEstimationProblem(
        sys, timepts, cost,
        trajectory_constraints=[disturbance_range_constraint(sys, lb, ub)],
        control_indices=[0],
        disturbance_indices=list(range(1, ndist + 1)),
    )
    result = problem.compute_estimate(x, u)
    xhat = np.asarray(result.states).reshape(ndist, npts)

    # Recover the estimated disturbance from the dynamics:
    # w[k] = x[k+1] - 0.5 x[k] - (u[k] on the first state)
    what = xhat[:, 1:] - 0.5 * xhat[:, :-1]
    what[0] -= u[0, :-1]
    return what


def test_estimated_disturbance_stays_within_bounds():
    w_true = np.array([[1.0, -1.0, 1.0, -1.0, 1.0, 0.0]])
    u = np.zeros((1, 6))
    what = estimate_disturbances(
        w_true, u, np.array([-0.2]), np.array([0.3]))

    assert np.all(what >= -0.2 - 1e-4)  # lb = -0.2, plus solver tolerance
    assert np.all(what <= 0.3 + 1e-4)   # ub = 0.3, plus solver tolerance
    # True values of +/-1 lie outside the range, so both bounds are reached
    assert what.min() == pytest.approx(-0.2, abs=1e-2)
    assert what.max() == pytest.approx(0.3, abs=1e-2)


def test_bounds_apply_to_disturbance_not_control():
    # The control (2.0) is far outside the disturbance range
    w_true = np.array([[0.1, -0.1, 0.1, -0.1, 0.1, 0.0]])
    u = 2.0 * np.ones((1, 6))
    what = estimate_disturbances(
        w_true, u, np.array([-0.2]), np.array([0.3]))

    # w_true lies inside [-0.2, 0.3] and the data are noise free.  The prior
    # on w (variance 1 against 0.01 for noise) shrinks it only slightly.
    np.testing.assert_allclose(what, w_true[:, :-1], abs=2e-2)


def test_each_disturbance_has_its_own_bounds():
    w_true = np.array([
        [2.0, -2.0, 2.0, -2.0, 2.0, 0.0],
        [2.0, -2.0, 2.0, -2.0, 2.0, 0.0],
    ])
    u = np.zeros((1, 6))
    lb = np.array([-0.2, -1.0])
    ub = np.array([0.3, 0.8])
    what = estimate_disturbances(w_true, u, lb, ub)

    # Channel 0 is limited to [-0.2, 0.3], channel 1 to [-1.0, 0.8]
    np.testing.assert_allclose(what.min(axis=1), [-0.2, -1.0], abs=1e-2)
    np.testing.assert_allclose(what.max(axis=1), [0.3, 0.8], abs=1e-2)

# NOT SETTLED: for a system with both control and disturbance inputs, the documentation does not say which inputs lb and ub refer to; should their length set the number of disturbances, and must it match the estimator's disturbance_indices?
