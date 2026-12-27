import numpy as np
import pytest

from control.statesp import StateSpace


def make_square_system(dt=0):
    A = [[-1.0, 0.0], [0.0, -2.0]]
    B = [[1.0, 0.0], [0.0, 1.0]]
    C = [[1.0, 2.0], [3.0, 4.0]]
    D = [[5.0, 6.0], [7.0, 8.0]]
    return StateSpace(A, B, C, D, dt)


def make_rectangular_system():
    # 3 states, 3 inputs, 2 outputs
    A = [[-1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [0.0, 0.0, -3.0]]
    B = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    C = [[1.0, 0.0, 2.0], [0.0, -1.0, 1.0]]
    D = [[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]]
    return StateSpace(A, B, C, D)


def assert_output(y, expected):
    assert isinstance(y, np.ndarray)
    assert y.size == len(expected)
    np.testing.assert_allclose(np.ravel(y), expected, rtol=1e-12, atol=1e-12)


def test_output_is_cx_plus_du():
    sys = make_square_system()
    y = sys.output(0.0, np.array([1.0, -1.0]), np.array([2.0, 3.0]))
    # Cx = [1 - 2, 3 - 4] = [-1, -1]
    # Du = [10 + 18, 14 + 24] = [28, 38]
    # y = [27, 37]
    assert_output(y, [27.0, 37.0])


def test_output_with_different_numbers_of_states_inputs_and_outputs():
    sys = make_rectangular_system()
    y = sys.output(0.0, np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
    # Cx = [1 + 0 + 6, 0 - 2 + 3] = [7, 1]
    # Du = [4 + 0 - 6, 8 + 5 + 0] = [-2, 13]
    # y = [5, 14]
    assert_output(y, [5.0, 14.0])


def test_output_siso():
    sys = StateSpace([[0.0, 1.0], [-2.0, -3.0]], [[0.0], [1.0]],
                     [[2.0, 3.0]], [[4.0]])
    y = sys.output(0.0, np.array([5.0, 6.0]), np.array([7.0]))
    # 2*5 + 3*6 + 4*7 = 10 + 18 + 28 = 56
    assert_output(y, [56.0])


def test_output_without_u_uses_zero_input():
    sys = make_square_system()
    y = sys.output(0.0, np.array([1.0, -1.0]))
    # Cx + D*0 = [1 - 2, 3 - 4] = [-1, -1]
    assert_output(y, [-1.0, -1.0])


def test_output_with_zero_state_is_feedthrough_only():
    sys = make_rectangular_system()
    y = sys.output(0.0, np.zeros(3), np.array([4.0, 5.0, 6.0]))
    # Du = [4 - 6, 8 + 5] = [-2, 13]
    assert_output(y, [-2.0, 13.0])


def test_output_accepts_array_like_lists():
    sys = make_square_system()
    y = sys.output(0.0, [1, -1], [2, 3])
    # Cx + Du = [-1 + 28, -1 + 38] = [27, 37]
    assert_output(y, [27.0, 37.0])


def test_output_does_not_truncate_fractional_values():
    sys = make_square_system()
    y = sys.output(0.0, [0.5, 0.25], [0.1, 0.2])
    # Cx = [0.5 + 0.5, 1.5 + 1.0] = [1.0, 2.5]
    # Du = [0.5 + 1.2, 0.7 + 1.6] = [1.7, 2.3]
    # y = [2.7, 4.8]
    assert_output(y, [2.7, 4.8])


@pytest.mark.parametrize("t", [-10.0, 0.0, 3.5, 1e6])
def test_output_ignores_time(t):
    sys = make_square_system()
    y = sys.output(t, [1.0, -1.0], [2.0, 3.0])
    # Time-invariant: [27, 37] for every t
    assert_output(y, [27.0, 37.0])


@pytest.mark.parametrize("dt", [True, 0.1, None])
def test_output_same_equation_for_other_timebases(dt):
    sys = make_square_system(dt)
    y = sys.output(0.0, [1.0, -1.0], [2.0, 3.0])
    # y = Cx + Du = [27, 37], independent of dt
    assert_output(y, [27.0, 37.0])


# LOOKS WRONG: the `output` docstring says "where A and B are the state-space matrices of the system", I would expect "C and D", because its equation is y = C x + D u.
