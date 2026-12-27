import numpy as np
import pytest
import control as ct

from control.optimal import quadratic_cost


def make_sys(nstates, ninputs):
    # One output, so that the state dimension differs from the output dimension
    return ct.ss(
        -np.eye(nstates),
        np.ones((nstates, ninputs)),
        np.ones((1, nstates)),
        np.zeros((1, ninputs)),
    )


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_returns_callable():
    cost = quadratic_cost(make_sys(2, 1), np.eye(2), np.eye(1))
    assert callable(cost)


def test_diagonal_weights_default_nominal_values():
    cost = quadratic_cost(make_sys(2, 1), np.diag([2.0, 3.0]), [[4.0]])
    got = cost(np.array([1.0, 2.0]), np.array([3.0]))
    check(got, 50.0)  # 2*1^2 + 3*2^2 + 4*3^2 = 2 + 12 + 36


def test_nominal_values_and_coupled_weights():
    cost = quadratic_cost(
        make_sys(2, 2), [[2.0, 1.0], [1.0, 3.0]], [[1.0, 0.0], [0.0, 2.0]],
        x0=np.array([1.0, -1.0]), u0=np.array([2.0, 1.0]))
    got = cost(np.array([3.0, 2.0]), np.array([5.0, -1.0]))
    # dx = [2, 3], Q dx = [7, 11], dx.Q.dx = 14 + 33 = 47
    # du = [3, -2], du.R.du = 9 + 8 = 17
    check(got, 64.0)  # 47 + 17


def test_cost_is_zero_at_nominal_point():
    x0 = np.array([1.5, -2.5])
    u0 = np.array([0.5])
    cost = quadratic_cost(
        make_sys(2, 1), [[2.0, 1.0], [1.0, 3.0]], [[4.0]], x0=x0, u0=u0)
    check(cost(x0.copy(), u0.copy()), 0.0)  # both differences are zero


def test_nonsymmetric_weight_follows_formula():
    cost = quadratic_cost(make_sys(2, 1), [[1.0, 4.0], [0.0, 2.0]], [[5.0]])
    got = cost(np.array([2.0, 3.0]), np.array([1.0]))
    # Q x = [14, 6], x.Q.x = 28 + 18 = 46; u.R.u = 5
    check(got, 51.0)  # 46 + 5


def test_negative_cross_term():
    cost = quadratic_cost(make_sys(2, 1), [[2.0, -1.0], [-1.0, 2.0]], [[1.0]])
    got = cost(np.array([1.0, 3.0]), np.array([-2.0]))
    # Q x = [-1, 5], x.Q.x = -1 + 15 = 14; u.R.u = 4
    check(got, 18.0)  # 14 + 4


def test_three_states_two_inputs():
    cost = quadratic_cost(
        make_sys(3, 2), np.diag([1.0, 2.0, 3.0]), np.diag([4.0, 5.0]))
    got = cost(np.array([1.0, -2.0, 3.0]), np.array([-1.0, 2.0]))
    # state: 1 + 8 + 27 = 36; input: 4 + 20 = 24
    check(got, 60.0)  # 36 + 24


def test_discrete_time_system():
    sys = ct.ss(np.eye(2), np.ones((2, 1)), np.ones((1, 2)), 0, dt=0.1)
    cost = quadratic_cost(sys, np.eye(2), [[2.0]])
    got = cost(np.array([3.0, 4.0]), np.array([1.0]))
    check(got, 27.0)  # 9 + 16 + 2*1, the formula has no dt factor


@pytest.mark.parametrize("scale, expected", [
    (1e-12, 5e-23),  # 50 * (1e-12)^2
    (1e12, 5e25),    # 50 * (1e12)^2
])
def test_extreme_signal_magnitudes(scale, expected):
    cost = quadratic_cost(make_sys(2, 1), np.diag([2.0, 3.0]), [[4.0]])
    got = cost(scale * np.array([1.0, 2.0]), scale * np.array([3.0]))
    check(got, expected)


@pytest.mark.parametrize("scale, expected", [
    (1e-12, 5e-11),  # 50 * 1e-12
    (1e12, 5e13),    # 50 * 1e12
])
def test_extreme_weight_magnitudes(scale, expected):
    cost = quadratic_cost(
        make_sys(2, 1), scale * np.diag([2.0, 3.0]), scale * np.array([[4.0]]))
    got = cost(np.array([1.0, 2.0]), np.array([3.0]))
    check(got, expected)


@pytest.mark.parametrize("scale, expected", [
    (1e-12, 6.4e-23),  # 64 * (1e-12)^2
    (1e12, 6.4e25),    # 64 * (1e12)^2
])
def test_extreme_magnitudes_with_nominal_values(scale, expected):
    cost = quadratic_cost(
        make_sys(2, 2), [[2.0, 1.0], [1.0, 3.0]], [[1.0, 0.0], [0.0, 2.0]],
        x0=scale * np.array([1.0, -1.0]), u0=scale * np.array([2.0, 1.0]))
    got = cost(scale * np.array([3.0, 2.0]), scale * np.array([5.0, -1.0]))
    check(got, expected)


def test_second_evaluation_of_same_cost_function():
    cost = quadratic_cost(
        make_sys(2, 1), np.diag([2.0, 3.0]), [[4.0]],
        x0=np.array([1.0, 1.0]), u0=np.array([1.0]))
    first = cost(np.array([2.0, 3.0]), np.array([4.0]))
    second = cost(np.array([0.0, 2.0]), np.array([3.0]))
    check(first, 50.0)   # 2*1 + 3*4 + 4*9
    check(second, 21.0)  # 2*1 + 3*1 + 4*4


def test_second_cost_function_with_changed_arguments():
    sys = make_sys(2, 1)
    Q = np.diag([2.0, 3.0])
    R = np.array([[4.0]])
    x = np.array([1.0, 2.0])
    u = np.array([3.0])

    first = quadratic_cost(sys, Q, R)
    check(first(x, u), 50.0)  # 2 + 12 + 36

    new_Q = quadratic_cost(sys, np.diag([5.0, 3.0]), R)
    check(new_Q(x, u), 53.0)  # 5 + 12 + 36

    new_R = quadratic_cost(sys, Q, np.array([[1.0]]))
    check(new_R(x, u), 23.0)  # 2 + 12 + 9

    new_x0 = quadratic_cost(sys, Q, R, x0=np.array([1.0, 0.0]))
    check(new_x0(x, u), 48.0)  # 0 + 12 + 36

    new_u0 = quadratic_cost(sys, Q, R, u0=np.array([1.0]))
    check(new_u0(x, u), 30.0)  # 2 + 12 + 4*2^2

    # The first cost function is unaffected by creating the others
    check(first(x, u), 50.0)  # 2 + 12 + 36
