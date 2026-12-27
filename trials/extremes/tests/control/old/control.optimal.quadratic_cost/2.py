import numpy as np
import pytest

import control as ct
from control.optimal import quadratic_cost


def make_sys(nstates, ninputs, dt=0):
    A = -np.eye(nstates)
    B = np.ones((nstates, ninputs))
    C = np.eye(nstates)
    D = np.zeros((nstates, ninputs))
    return ct.ss(A, B, C, D, dt)


def value(result):
    assert np.size(result) == 1
    return np.asarray(result).item()


def test_returns_callable():
    cost = quadratic_cost(make_sys(2, 1), np.eye(2), np.eye(1))
    assert callable(cost)


def test_default_reference_is_origin():
    cost = quadratic_cost(make_sys(2, 1), np.diag([2, 3]), [[5]])
    # 2*1^2 + 3*2^2 + 5*3^2 = 2 + 12 + 45 = 59
    assert value(cost(np.array([1, 2]), np.array([3]))) == pytest.approx(59)


def test_off_diagonal_weights():
    Q = [[2, 1], [1, 3]]
    R = [[4, 1], [1, 2]]
    cost = quadratic_cost(make_sys(2, 2), Q, R)
    # state: 2*1 + 2*1*(1*-2) + 3*4 = 10
    # input: 4*4 + 2*1*(2*3) + 2*9 = 46
    # total: 56
    result = cost(np.array([1, -2]), np.array([2, 3]))
    assert value(result) == pytest.approx(56)


def test_nonsymmetric_Q_follows_formula():
    cost = quadratic_cost(make_sys(2, 1), [[1, 4], [0, 2]], [[1]])
    # x^T Q x = 1*1*1 + 4*1*3 + 0 + 2*3*3 = 1 + 12 + 18 = 31
    assert value(cost(np.array([1, 3]), np.array([0]))) == pytest.approx(31)


def test_nonzero_x0_and_u0():
    cost = quadratic_cost(
        make_sys(2, 1), np.diag([2, 3]), [[5]],
        x0=np.array([1, -1]), u0=np.array([2]))
    # dx = [4-1, 1-(-1)] = [3, 2]; du = -1-2 = -3
    # 2*9 + 3*4 + 5*9 = 18 + 12 + 45 = 75
    assert value(cost(np.array([4, 1]), np.array([-1]))) == pytest.approx(75)


def test_cost_is_zero_at_nominal_point():
    x0 = np.array([1.5, -2.5])
    u0 = np.array([0.5, 4.0])
    cost = quadratic_cost(
        make_sys(2, 2), [[2, 1], [1, 3]], [[4, 1], [1, 2]], x0=x0, u0=u0)
    # dx = 0 and du = 0, so cost = 0
    assert value(cost(x0, u0)) == pytest.approx(0)


def test_only_x0_given():
    cost = quadratic_cost(
        make_sys(2, 1), np.eye(2), [[2]], x0=np.array([1, 2]))
    # dx = [2, 3]; du = 3; 4 + 9 + 2*9 = 31
    assert value(cost(np.array([3, 5]), np.array([3]))) == pytest.approx(31)


def test_only_u0_given():
    cost = quadratic_cost(
        make_sys(2, 1), np.eye(2), [[2]], u0=np.array([1]))
    # dx = [3, 5]; du = 4-1 = 3; 9 + 25 + 2*9 = 52
    assert value(cost(np.array([3, 5]), np.array([4]))) == pytest.approx(52)


def test_different_state_and_input_dimensions():
    cost = quadratic_cost(
        make_sys(3, 2), np.diag([1, 2, 3]), np.diag([4, 5]))
    # state: 1*1 + 2*1 + 3*4 = 15; input: 4*1 + 5*1 = 9; total 24
    result = cost(np.array([1, 1, 2]), np.array([1, -1]))
    assert value(result) == pytest.approx(24)


def test_repeated_evaluation_does_not_change_inputs():
    x0 = np.array([1.0, 1.0])
    u0 = np.array([1.0])
    x = np.array([2.0, 3.0])
    u = np.array([4.0])
    cost = quadratic_cost(make_sys(2, 1), np.eye(2), np.eye(1), x0=x0, u0=u0)
    # dx = [1, 2]; du = 3; 1 + 4 + 9 = 14
    assert value(cost(x, u)) == pytest.approx(14)
    assert value(cost(x, u)) == pytest.approx(14)
    np.testing.assert_array_equal(x, [2.0, 3.0])
    np.testing.assert_array_equal(u, [4.0])
    np.testing.assert_array_equal(x0, [1.0, 1.0])
    np.testing.assert_array_equal(u0, [1.0])


def test_discrete_time_system():
    cost = quadratic_cost(make_sys(2, 1, dt=0.1), np.eye(2), [[3]])
    # 1 + 4 + 3*4 = 17 (formula has no dependence on the timebase)
    assert value(cost(np.array([1, 2]), np.array([2]))) == pytest.approx(17)


def test_nonlinear_io_system():
    sys = ct.nlsys(
        lambda t, x, u, params: -x + u[0], None,
        inputs=1, states=2, outputs=2)
    cost = quadratic_cost(sys, np.eye(2), [[2]])
    # 9 + 16 + 2*1 = 27
    assert value(cost(np.array([3, 4]), np.array([1]))) == pytest.approx(27)


def test_Q_dimension_mismatch_is_rejected():
    with pytest.raises(Exception):
        cost = quadratic_cost(make_sys(2, 1), np.eye(3), np.eye(1))
        cost(np.array([1, 2]), np.array([1]))


def test_R_dimension_mismatch_is_rejected():
    with pytest.raises(Exception):
        cost = quadratic_cost(make_sys(2, 1), np.eye(2), np.eye(3))
        cost(np.array([1, 2]), np.array([1]))


# NOT SETTLED: x0 and u0 are documented as 1D arrays but default to the scalar 0; should a nonzero scalar be applied to every component or rejected?
