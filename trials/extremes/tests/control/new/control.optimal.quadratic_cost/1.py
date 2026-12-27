import numpy as np
import pytest
import control as ct
from control.optimal import quadratic_cost


Q2 = [[2.0, 1.0], [1.0, 3.0]]
R2 = [[4.0, 1.0], [1.0, 2.0]]


def make_sys(nstates=2, ninputs=2, dt=0):
    A = -np.eye(nstates)
    B = np.ones((nstates, ninputs))
    C = np.ones((1, nstates))
    D = np.zeros((1, ninputs))
    return ct.ss(A, B, C, D, dt)


def evaluate(cost, x, u):
    value = np.asarray(cost(np.array(x, dtype=float), np.array(u, dtype=float)))
    assert value.size == 1
    return value.item()


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_returns_callable():
    assert callable(quadratic_cost(make_sys(), Q2, R2))


def test_diagonal_weights():
    cost = quadratic_cost(make_sys(), np.diag([2.0, 3.0]), np.diag([5.0, 7.0]))
    # state: 2*1 + 3*4 = 14; input: 5*9 + 7*16 = 157; total 171
    check(evaluate(cost, [1, 2], [3, 4]), 171.0)


def test_coupled_weights():
    cost = quadratic_cost(make_sys(), Q2, R2)
    # Q x = [0, -5], x'Qx = 10; R u = [13, 5], u'Ru = 44; total 54
    check(evaluate(cost, [1, -2], [3, 1]), 54.0)


def test_nonsymmetric_weights():
    cost = quadratic_cost(
        make_sys(), [[1.0, 2.0], [0.0, 3.0]], [[2.0, 0.0], [5.0, 1.0]])
    # state: 1 + 2 + 0 + 3 = 6; input: 2 + 0 + 5 + 1 = 8; total 14
    check(evaluate(cost, [1, 1], [1, 1]), 14.0)


def test_nominal_offsets():
    cost = quadratic_cost(
        make_sys(), Q2, R2, x0=np.array([1.0, -1.0]), u0=np.array([2.0, 1.0]))
    # dx = [3, 2], Q dx = [9 - 1, 9] = [8, 9], dx'Qdx = 24 + 18 = 42
    # du = [3, -2], R du = [10, -1], du'Rdu = 30 + 2 = 32; total 74
    check(evaluate(cost, [4, 1], [5, -1]), 74.0)


def test_zero_cost_at_nominal():
    cost = quadratic_cost(
        make_sys(), Q2, R2, x0=np.array([1.0, -1.0]), u0=np.array([2.0, 1.0]))
    # dx = 0 and du = 0, so cost = 0
    assert evaluate(cost, [1, -1], [2, 1]) == 0


def test_state_and_input_dimensions_differ():
    cost = quadratic_cost(
        make_sys(nstates=3, ninputs=1), np.diag([1.0, 2.0, 3.0]), [[4.0]])
    # state: 1*1 + 2*4 + 3*9 = 36; input: 4*4 = 16; total 52
    check(evaluate(cost, [1, 2, 3], [2]), 52.0)


def test_discrete_time_system():
    cost = quadratic_cost(make_sys(dt=0.1), Q2, R2)
    # same as the coupled case: 10 + 44 = 54
    check(evaluate(cost, [1, -2], [3, 1]), 54.0)


@pytest.mark.parametrize("scale, expected", [
    # 54 * (1e-12)**2 = 54e-24
    (1e-12, 54e-24),
    # 54 * (1e12)**2 = 54e24
    (1e12, 54e24),
])
def test_extreme_signal_scales(scale, expected):
    cost = quadratic_cost(make_sys(), Q2, R2)
    x = [1 * scale, -2 * scale]
    u = [3 * scale, 1 * scale]
    check(evaluate(cost, x, u), expected)


@pytest.mark.parametrize("scale, expected", [
    # 74 * (1e-11)**2 = 74e-22
    (1e-11, 74e-22),
    # 74 * (1e11)**2 = 74e22
    (1e11, 74e22),
])
def test_extreme_scales_with_offsets(scale, expected):
    cost = quadratic_cost(
        make_sys(), Q2, R2,
        x0=scale * np.array([1.0, -1.0]), u0=scale * np.array([2.0, 1.0]))
    x = scale * np.array([4.0, 1.0])
    u = scale * np.array([5.0, -1.0])
    check(evaluate(cost, x, u), expected)


@pytest.mark.parametrize("scale, expected", [
    # 54 * 1e-12 = 54e-12
    (1e-12, 54e-12),
    # 54 * 1e12 = 54e12
    (1e12, 54e12),
])
def test_extreme_weight_scales(scale, expected):
    cost = quadratic_cost(
        make_sys(), scale * np.array(Q2), scale * np.array(R2))
    check(evaluate(cost, [1, -2], [3, 1]), expected)


def test_second_evaluation_with_new_arguments():
    cost = quadratic_cost(make_sys(), Q2, R2)
    # 10 + 44 = 54
    check(evaluate(cost, [1, -2], [3, 1]), 54.0)
    # x = [2, -4] gives 4*10 = 40; u unchanged gives 44; total 84
    check(evaluate(cost, [2, -4], [3, 1]), 84.0)
    # x = [2, -4] gives 40; u = [0, 0] gives 0; total 40
    check(evaluate(cost, [2, -4], [0, 0]), 40.0)


def test_second_cost_function_on_same_system():
    sys = make_sys()
    first = quadratic_cost(sys, Q2, R2)
    # 10 + 44 = 54
    check(evaluate(first, [1, -2], [3, 1]), 54.0)
    second = quadratic_cost(sys, Q2, R2, x0=np.array([1.0, -2.0]))
    # dx = 0, so only the input cost 44 remains
    check(evaluate(second, [1, -2], [3, 1]), 44.0)
    # creating the second function leaves the first one unchanged: 54
    check(evaluate(first, [1, -2], [3, 1]), 54.0)
