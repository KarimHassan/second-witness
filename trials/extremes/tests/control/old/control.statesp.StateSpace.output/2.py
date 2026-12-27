from control.statesp import StateSpace
import numpy as np
import pytest


def make_siso(dt=0):
    return StateSpace([[1, 2], [3, 4]], [[5], [6]], [[7, 8]], [[9]], dt)


def make_mimo():
    A = [[-1, 0], [0, -2]]
    B = [[1, 2], [3, 4]]
    C = [[1, 2], [3, 4], [5, 6]]
    D = [[1, 0], [0, -1], [2, 3]]
    return StateSpace(A, B, C, D)


def check(y, expected):
    assert isinstance(y, np.ndarray)
    assert y.size == len(expected)
    np.testing.assert_allclose(np.ravel(y), expected, rtol=1e-12, atol=1e-12)


def test_siso_output_is_cx_plus_du():
    y = make_siso().output(0.0, np.array([1, 2]), np.array([3]))
    # 7*1 + 8*2 + 9*3 = 7 + 16 + 27 = 50
    check(y, [50])


def test_siso_omitted_input_is_zero():
    y = make_siso().output(0.0, np.array([1, 2]))
    # 7*1 + 8*2 + 9*0 = 23
    check(y, [23])


def test_mimo_output():
    y = make_mimo().output(0.0, np.array([2, -1]), np.array([4, 5]))
    # row 1: (1*2 + 2*-1) + (1*4 + 0*5)  = 0 + 4  = 4
    # row 2: (3*2 + 4*-1) + (0*4 + -1*5) = 2 - 5  = -3
    # row 3: (5*2 + 6*-1) + (2*4 + 3*5)  = 4 + 23 = 27
    check(y, [4, -3, 27])


def test_mimo_omitted_input_is_zero():
    y = make_mimo().output(0.0, np.array([2, -1]))
    # C x = [1*2 + 2*-1, 3*2 + 4*-1, 5*2 + 6*-1] = [0, 2, 4]
    check(y, [0, 2, 4])


def test_zero_state_gives_feedthrough_only():
    y = make_mimo().output(0.0, np.array([0, 0]), np.array([4, 5]))
    # D u = [1*4 + 0*5, 0*4 - 1*5, 2*4 + 3*5] = [4, -5, 23]
    check(y, [4, -5, 23])


def test_list_inputs_are_accepted():
    y = make_mimo().output(0.0, [2, -1], [4, 5])
    # same arithmetic as the MIMO case: [0+4, 2-5, 4+23]
    check(y, [4, -3, 27])


def test_non_integer_values():
    sys = StateSpace([[0, 1], [-1, 0]], [[1, 0], [0, 1]],
                     [[0.5, -1.5]], [[0.25, 2.0]])
    y = sys.output(0.0, np.array([4.0, 2.0]), np.array([8.0, -1.0]))
    # (0.5*4 - 1.5*2) + (0.25*8 + 2.0*-1) = (2 - 3) + (2 - 2) = -1
    check(y, [-1.0])


@pytest.mark.parametrize("t", [-5.0, 0.0, 1.5, 1e6])
def test_time_argument_is_ignored(t):
    y = make_siso().output(t, np.array([1, 2]), np.array([3]))
    # 7 + 16 + 27 = 50 for every t
    check(y, [50])


@pytest.mark.parametrize("dt", [True, 0.1, None])
def test_same_output_equation_for_other_timebases(dt):
    y = make_siso(dt).output(0, np.array([1, 2]), np.array([3]))
    # 7 + 16 + 27 = 50; y = C x + D u does not involve dt
    check(y, [50])


def test_output_does_not_depend_on_a_or_b():
    sys = StateSpace([[100, -50], [25, 75]], [[-30], [40]], [[7, 8]], [[9]])
    y = sys.output(0.0, np.array([1, 2]), np.array([3]))
    # only C and D enter: 7 + 16 + 27 = 50
    check(y, [50])


# LOOKS WRONG: the `output` docstring says "where A and B are the state-space matrices of the system", I would expect "C and D", since the stated equation is y = C x + D u.
# LOOKS WRONG: the `output` docstring says `t` is included "so that the dynamics can be passed" to integrators, I would expect wording about the output function, since the text appears to be copied from `dynamics`.
# NOT SETTLED: the shape of the returned array is not stated; should a single-output system return shape (1,) or a scalar (0-d) array, and do column-vector x and u give a 1-D or a column result?
