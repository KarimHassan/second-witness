import numpy as np
import pytest

from control.statesp import StateSpace

A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]]
C = [[1.0, 0.0]]
D = [[11.0, 12.0, 13.0]]


def make_sys(dt=0):
    return StateSpace(A, B, C, D, dt)


def check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_continuous_state_and_input():
    result = make_sys().dynamics(0.0, np.array([1.0, -1.0]), np.array([1.0, 2.0, 3.0]))
    # Ax = [1*1 + 2*(-1), 3*1 + 4*(-1)] = [-1, -1]
    # Bu = [5 + 12 + 21, 8 + 18 + 30] = [38, 56]
    # Ax + Bu = [37, 55]
    check(result, [37.0, 55.0])


@pytest.mark.parametrize("dt", [0.1, 2.0, True, None])
def test_other_timebases_return_ax_plus_bu(dt):
    result = make_sys(dt).dynamics(0.0, [1.0, -1.0], [1.0, 2.0, 3.0])
    # Ax + Bu = [-1 + 38, -1 + 56] = [37, 55], with no scaling by dt
    check(result, [37.0, 55.0])


@pytest.mark.parametrize("dt", [0, 0.5])
def test_omitted_input_is_zero(dt):
    result = make_sys(dt).dynamics(0.0, [2.0, 3.0])
    # Ax = [1*2 + 2*3, 3*2 + 4*3] = [8, 18]
    check(result, [8.0, 18.0])


def test_zero_state_gives_input_term():
    result = make_sys().dynamics(0.0, [0.0, 0.0], [1.0, 0.0, -1.0])
    # Bu = [5 - 7, 8 - 10] = [-2, -2]
    check(result, [-2.0, -2.0])


@pytest.mark.parametrize("t", [-3.0, 0.0, 7.5, 1e6])
def test_time_is_ignored(t):
    result = make_sys().dynamics(t, [1.0, 1.0], [1.0, 1.0, 1.0])
    # Ax = [3, 7]; Bu = [18, 27]; sum = [21, 34]
    check(result, [21.0, 34.0])


def test_integer_inputs_are_not_truncated():
    sys = StateSpace([[0.5, 0.0], [0.0, 0.25]], [[0.1], [0.2]], [[1, 0]], [[0]])
    result = sys.dynamics(0, [1, 3], [1])
    # Ax = [0.5, 0.75]; Bu = [0.1, 0.2]; sum = [0.6, 0.95]
    check(result, [0.6, 0.95])


def test_single_state_system():
    sys = StateSpace([[-2.0]], [[3.0]], [[1.0]], [[9.0]])
    result = sys.dynamics(0.0, [4.0], [5.0])
    # -2*4 + 3*5 = -8 + 15 = 7
    check(result, [7.0])


def test_more_states_than_inputs_and_outputs():
    sys = StateSpace(
        [[0, 1, 0], [0, 0, 1], [-1, -2, -3]],
        [[0], [0], [1]],
        [[1, 0, 0]],
        [[0]],
    )
    result = sys.dynamics(0.0, [1.0, 2.0, 3.0], [4.0])
    # Ax = [2, 3, -1 - 4 - 9 = -14]; Bu = [0, 0, 4]; sum = [2, 3, -10]
    check(result, [2.0, 3.0, -10.0])


def test_arguments_and_matrices_are_not_modified():
    sys = make_sys()
    x = np.array([1.0, -1.0])
    u = np.array([1.0, 2.0, 3.0])
    sys.dynamics(0.0, x, u)
    np.testing.assert_array_equal(x, [1.0, -1.0])
    np.testing.assert_array_equal(u, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(sys.A, A)
    np.testing.assert_array_equal(sys.B, B)


@pytest.mark.parametrize("x", [[1.0], [1.0, 2.0, 3.0]])
def test_wrong_state_length_is_rejected(x):
    with pytest.raises(Exception):
        make_sys().dynamics(0.0, x, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("u", [[1.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
def test_wrong_input_length_is_rejected(u):
    with pytest.raises(Exception):
        make_sys().dynamics(0.0, [1.0, 2.0], u)


# LOOKS WRONG: the signature accepts `params` but the Parameters section omits it, I would expect it to be documented (e.g. as ignored), since callers cannot tell whether it affects the result.

# NOT SETTLED: the returned shape is only given as "ndarray"; if `x` or `u` is a column vector of shape (n, 1), should the result be (nstates,) or (nstates, 1)?
