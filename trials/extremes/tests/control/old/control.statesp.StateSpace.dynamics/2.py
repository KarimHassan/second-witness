import numpy as np
import pytest

from control.statesp import StateSpace

A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]
C = [[1, 0]]
D = [[9, 10]]
X = [1, -1]
U = [2, 3]


def check(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == (len(expected),)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dt", [0, True, 0.1, 2.5, None])
def test_state_and_input_for_each_timebase(dt):
    sys = StateSpace(A, B, C, D, dt)
    # A x = [1*1 + 2*(-1), 3*1 + 4*(-1)] = [-1, -1]
    # B u = [5*2 + 6*3, 7*2 + 8*3] = [28, 38]
    # A x + B u = [27, 37]
    check(sys.dynamics(0, np.array(X), np.array(U)), [27, 37])


@pytest.mark.parametrize("dt", [0, 0.1])
def test_omitted_input_is_zero(dt):
    sys = StateSpace(A, B, C, D, dt)
    # A x + B [0, 0] = [-1, -1]
    check(sys.dynamics(0, np.array(X)), [-1, -1])


def test_explicit_none_input_is_zero():
    sys = StateSpace(A, B, C, D)
    # A x = [-1, -1]
    check(sys.dynamics(0, np.array(X), None), [-1, -1])


def test_zero_state_gives_input_term():
    sys = StateSpace(A, B, C, D)
    # A [0, 0] + B u = [28, 38]
    check(sys.dynamics(0, np.array([0, 0]), np.array(U)), [28, 38])


@pytest.mark.parametrize("t", [-5.0, 0.0, 1.7, 1e6])
def test_time_is_ignored(t):
    sys = StateSpace(A, B, C, D)
    # A x + B u = [27, 37] for any t
    check(sys.dynamics(t, np.array(X), np.array(U)), [27, 37])


def test_list_inputs():
    sys = StateSpace(A, B, C, D)
    # A x + B u = [-1 + 28, -1 + 38] = [27, 37]
    check(sys.dynamics(0, X, U), [27, 37])


@pytest.mark.parametrize("dt", [0, True])
def test_three_states_one_input_two_outputs(dt):
    sys = StateSpace(
        [[0, 1, 0], [0, 0, 1], [-1, -2, -3]],
        [[0], [0], [1]],
        [[1, 0, 0], [0, 1, 0]],
        [[0], [0]],
        dt,
    )
    # A x = [2, 3, -1*1 - 2*2 - 3*3] = [2, 3, -14]
    # B u = [0, 0, 4]
    # sum = [2, 3, -10]
    check(sys.dynamics(0, np.array([1, 2, 3]), np.array([4])), [2, 3, -10])


def test_noninteger_values():
    sys = StateSpace([[-0.5]], [[0.25]], [[1]], [[0]])
    # -0.5*4 + 0.25*2 = -2 + 0.5 = -1.5
    check(sys.dynamics(0, np.array([4.0]), np.array([2.0])), [-1.5])


def test_complex_free_float_matrices():
    sys = StateSpace([[0.1, -0.2], [0.3, 0.4]], [[1.5], [-2.5]],
                     [[1, 1]], [[0]])
    # A x = [0.1*10 - 0.2*20, 0.3*10 + 0.4*20] = [-3, 11]
    # B u = [1.5*2, -2.5*2] = [3, -5]
    # sum = [0, 6]
    check(sys.dynamics(0, np.array([10.0, 20.0]), np.array([2.0])), [0, 6])


def test_output_matrices_do_not_affect_dynamics():
    sys = StateSpace(A, B, [[100, -100]], [[50, 60]])
    # only A and B enter: A x + B u = [27, 37]
    check(sys.dynamics(0, X, U), [27, 37])


def test_repeated_calls_do_not_advance_state():
    sys = StateSpace(A, B, C, D, 1.0)
    # the state is passed in, so both calls give A x + B u = [27, 37]
    check(sys.dynamics(0, X, U), [27, 37])
    check(sys.dynamics(1, X, U), [27, 37])


def test_wrong_state_length_is_rejected():
    sys = StateSpace(A, B, C, D)
    with pytest.raises(Exception):
        sys.dynamics(0, np.array([1, 2, 3]), np.array(U))


def test_wrong_input_length_is_rejected():
    sys = StateSpace(A, B, C, D)
    with pytest.raises(Exception):
        sys.dynamics(0, np.array(X), np.array([1, 2, 3]))


# NOT SETTLED: the return shape for column-vector inputs is not stated; should `x` of shape (n, 1) give a result of shape (n,) or (n, 1)?
