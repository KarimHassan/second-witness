import numpy as np
import pytest

from control.statesp import StateSpace

A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
B2 = np.array([[5.0], [6.0]])
C2 = np.array([[1.0, 1.0]])
D2 = np.array([[2.0]])

A3 = np.array([[-1.0, 0.5, 2.0], [0.0, -3.0, 1.0], [4.0, 1.0, -2.0]])
B3 = np.array([[1.0, 0.0], [2.0, -1.0], [0.0, 3.0]])
C3 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
D3 = np.array([[1.0, 2.0], [3.0, 4.0]])


def check(got, expected):
    assert isinstance(got, np.ndarray)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("dt", [0, True, 0.1, None])
def test_dynamics_is_ax_plus_bu_for_every_timebase(dt):
    sys = StateSpace(A2, B2, C2, D2, dt)
    # Ax = [1*7 + 2*8, 3*7 + 4*8] = [23, 53]
    # Bu = [5*9, 6*9] = [45, 54]
    # sum = [68, 107], with no scaling by dt
    check(sys.dynamics(0.0, [7.0, 8.0], [9.0]), [68.0, 107.0])


def test_dynamics_multiple_inputs():
    sys = StateSpace(A3, B3, C3, D3)
    # Ax = [-1 + 1 - 2, 0 - 6 - 1, 4 + 2 + 2] = [-2, -7, 8]
    # Bu = [0.5 + 0, 1 - 4, 0 + 12] = [0.5, -3, 12]
    # sum = [-1.5, -10, 20]
    check(sys.dynamics(0.0, [1.0, 2.0, -1.0], [0.5, 4.0]), [-1.5, -10.0, 20.0])


def test_dynamics_omitted_input_is_zero():
    sys = StateSpace(A3, B3, C3, D3)
    # Ax = [-1 + 1 - 2, 0 - 6 - 1, 4 + 2 + 2] = [-2, -7, 8]
    check(sys.dynamics(0.0, [1.0, 2.0, -1.0]), [-2.0, -7.0, 8.0])


@pytest.mark.parametrize("t", [-5.0, 0.0, 3.7, 1e12])
def test_dynamics_ignores_time(t):
    sys = StateSpace(A2, B2, C2, D2)
    # [23 + 45, 53 + 54] = [68, 107] for any t
    check(sys.dynamics(t, [7.0, 8.0], [9.0]), [68.0, 107.0])


def test_dynamics_accepts_tuples_and_integers():
    sys = StateSpace(A2, B2, C2, D2)
    # [23 + 45, 53 + 54] = [68, 107]
    check(sys.dynamics(0, (7, 8), (9,)), [68.0, 107.0])


def test_dynamics_very_small_state_and_input():
    sys = StateSpace(A2, B2, C2, D2)
    # linear: [68, 107] * 1e-12
    check(sys.dynamics(0.0, [7e-12, 8e-12], [9e-12]), [68e-12, 107e-12])


def test_dynamics_very_large_state_and_input():
    sys = StateSpace(A2, B2, C2, D2)
    # linear: [68, 107] * 1e12
    check(sys.dynamics(0.0, [7e12, 8e12], [9e12]), [68e12, 107e12])


def test_dynamics_very_small_matrices():
    sys = StateSpace(A2 * 1e-12, B2 * 1e-12, C2, D2)
    # linear in (A, B): [68, 107] * 1e-12
    check(sys.dynamics(0.0, [7.0, 8.0], [9.0]), [68e-12, 107e-12])


def test_dynamics_very_large_matrices():
    sys = StateSpace(A2 * 1e12, B2 * 1e12, C2, D2)
    # linear in (A, B): [68, 107] * 1e12
    check(sys.dynamics(0.0, [7.0, 8.0], [9.0]), [68e12, 107e12])


def test_dynamics_small_input_alone():
    sys = StateSpace(A2, B2, C2, D2)
    # Ax = [0, 0]; Bu = [5 * 9e-12, 6 * 9e-12] = [45e-12, 54e-12]
    check(sys.dynamics(0.0, [0.0, 0.0], [9e-12]), [45e-12, 54e-12])


def test_dynamics_second_call_with_new_state():
    sys = StateSpace(A2, B2, C2, D2)
    first = sys.dynamics(0.0, [7.0, 8.0], [9.0])
    second = sys.dynamics(0.0, [1.0, -1.0], [9.0])
    # Ax = [1 - 2, 3 - 4] = [-1, -1]; Bu = [45, 54]; sum = [44, 53]
    check(second, [44.0, 53.0])
    # the earlier result, [68, 107], must not be overwritten
    check(first, [68.0, 107.0])


def test_dynamics_second_call_with_new_input():
    sys = StateSpace(A2, B2, C2, D2)
    sys.dynamics(0.0, [7.0, 8.0], [9.0])
    # Ax = [23, 53]; Bu = [-10, -12]; sum = [13, 41]
    check(sys.dynamics(0.0, [7.0, 8.0], [-2.0]), [13.0, 41.0])


def test_dynamics_omitted_input_after_given_input():
    sys = StateSpace(A2, B2, C2, D2)
    sys.dynamics(0.0, [7.0, 8.0], [9.0])
    # u is zero again: Ax = [23, 53]
    check(sys.dynamics(0.0, [7.0, 8.0]), [23.0, 53.0])


def test_dynamics_does_not_modify_arguments_or_matrices():
    sys = StateSpace(A2, B2, C2, D2)
    x = np.array([7.0, 8.0])
    u = np.array([9.0])
    sys.dynamics(0.0, x, u)
    np.testing.assert_array_equal(x, [7.0, 8.0])
    np.testing.assert_array_equal(u, [9.0])
    np.testing.assert_array_equal(sys.A, A2)
    np.testing.assert_array_equal(sys.B, B2)
