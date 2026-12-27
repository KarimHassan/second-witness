import numpy as np
import pytest
import control as ct
from control.optimal import quadratic_cost


def make_sys(nstates=2, ninputs=1, dt=0):
    A = 0.5 * np.eye(nstates)
    B = np.ones((nstates, ninputs))
    C = np.ones((1, nstates))  # output differs from state in size and value
    D = np.zeros((1, ninputs))
    return ct.ss(A, B, C, D, dt=dt)


def value(result):
    assert np.size(result) == 1
    return np.asarray(result).item()


def test_returns_callable():
    cost = quadratic_cost(make_sys(), np.eye(2), np.eye(1))
    assert callable(cost)


def test_identity_weights_default_nominals():
    cost = quadratic_cost(make_sys(), np.eye(2), np.eye(1))
    # 1^2 + 2^2 + 3^2 = 14
    assert value(cost(np.array([1.0, 2.0]), np.array([3.0]))) == pytest.approx(14)


def test_no_one_half_factor_scalar_system():
    cost = quadratic_cost(make_sys(1, 1), [[2.0]], [[5.0]])
    # 2*3^2 + 5*2^2 = 18 + 20 = 38
    assert value(cost(np.array([3.0]), np.array([2.0]))) == pytest.approx(38)


def test_state_term_only():
    Q = np.array([[2.0, 1.0], [1.0, 3.0]])
    cost = quadratic_cost(make_sys(), Q, np.zeros((1, 1)))
    # 2*1 + 2*(1*1*(-2)) + 3*4 = 2 - 4 + 12 = 10
    assert value(cost(np.array([1.0, -2.0]), np.array([7.0]))) == pytest.approx(10)


def test_input_term_only_multiple_inputs():
    R = np.array([[4.0, 1.0], [1.0, 2.0]])
    cost = quadratic_cost(make_sys(2, 2), np.zeros((2, 2)), R)
    # 4*1 + 2*(1*1*3) + 2*9 = 4 + 6 + 18 = 28
    assert value(cost(np.array([5.0, 6.0]), np.array([1.0, 3.0]))) == pytest.approx(28)


def test_nonsymmetric_weights():
    Q = np.array([[1.0, 2.0], [0.0, 3.0]])
    R = np.array([[1.0, 4.0], [0.0, 1.0]])
    cost = quadratic_cost(make_sys(2, 2), Q, R)
    # x term: 1*1 + 2*1*2 + 3*4 = 17; u term: 1*4 + 4*2*3 + 1*9 = 37; total 54
    assert value(cost(np.array([1.0, 2.0]), np.array([2.0, 3.0]))) == pytest.approx(54)


def test_nominal_values_are_subtracted():
    Q = np.diag([2.0, 3.0])
    R = np.array([[4.0]])
    cost = quadratic_cost(
        make_sys(), Q, R, x0=np.array([1.0, -1.0]), u0=np.array([2.0]))
    # dx = [3, 3], du = [-3]; 2*9 + 3*9 + 4*9 = 81
    assert value(cost(np.array([4.0, 2.0]), np.array([-1.0]))) == pytest.approx(81)


def test_zero_cost_at_nominal():
    x0 = np.array([1.5, -2.5])
    u0 = np.array([0.5, 4.0])
    cost = quadratic_cost(make_sys(2, 2), np.eye(2), np.eye(2), x0=x0, u0=u0)
    # dx = 0 and du = 0, so cost = 0
    assert value(cost(x0, u0)) == pytest.approx(0)


def test_only_x0_given():
    cost = quadratic_cost(
        make_sys(), np.eye(2), np.eye(1), x0=np.array([1.0, 1.0]))
    # (2-1)^2 + (3-1)^2 + 2^2 = 1 + 4 + 4 = 9
    assert value(cost(np.array([2.0, 3.0]), np.array([2.0]))) == pytest.approx(9)


def test_only_u0_given():
    cost = quadratic_cost(make_sys(), np.eye(2), np.eye(1), u0=np.array([5.0]))
    # 1^2 + 2^2 + (2-5)^2 = 1 + 4 + 9 = 14
    assert value(cost(np.array([1.0, 2.0]), np.array([2.0]))) == pytest.approx(14)


def test_array_like_weights_as_lists():
    cost = quadratic_cost(make_sys(), [[1, 0], [0, 2]], [[3]])
    # 1*4 + 2*9 + 3*16 = 4 + 18 + 48 = 70
    assert value(cost(np.array([2, 3]), np.array([4]))) == pytest.approx(70)


def test_discrete_time_system():
    cost = quadratic_cost(make_sys(dt=True), np.eye(2), 2 * np.eye(1))
    # 1 + 1 + 2*2^2 = 10
    assert value(cost(np.array([1.0, 1.0]), np.array([2.0]))) == pytest.approx(10)


def test_repeated_evaluation_is_independent():
    cost = quadratic_cost(make_sys(), np.eye(2), np.eye(1))
    x = np.array([1.0, 2.0])
    u = np.array([3.0])
    # 1 + 4 + 9 = 14 on every call
    assert value(cost(x, u)) == pytest.approx(14)
    assert value(cost(x, u)) == pytest.approx(14)
    np.testing.assert_array_equal(x, [1.0, 2.0])
    np.testing.assert_array_equal(u, [3.0])


def test_Q_dimension_mismatch_rejected():
    with pytest.raises(Exception):
        cost = quadratic_cost(make_sys(), np.eye(3), np.eye(1))
        cost(np.array([1.0, 2.0]), np.array([1.0]))


def test_R_dimension_mismatch_rejected():
    with pytest.raises(Exception):
        cost = quadratic_cost(make_sys(), np.eye(2), np.eye(3))
        cost(np.array([1.0, 2.0]), np.array([1.0]))
