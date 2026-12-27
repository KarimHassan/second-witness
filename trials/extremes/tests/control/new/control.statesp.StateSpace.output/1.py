import numpy as np
import pytest

from control.statesp import StateSpace


A = [[-1.0, 2.0], [0.5, -3.0]]
B = [[1.0, 0.0], [2.0, -1.0]]
C = [[1.0, 2.0], [-3.0, 4.0]]
D = [[5.0, -1.0], [0.5, 2.0]]


def make_mimo(dt=0):
    return StateSpace(A, B, C, D, dt)


def check(got, expected):
    assert isinstance(got, np.ndarray)
    expected = np.asarray(expected, dtype=float)
    assert got.size == expected.size
    np.testing.assert_allclose(np.ravel(got), expected, rtol=1e-9)


def test_mimo_output_with_input():
    y = make_mimo().output(0.0, np.array([2.0, 3.0]), np.array([1.0, 4.0]))
    # y0 = (1*2 + 2*3) + (5*1 - 1*4) = 8 + 1 = 9
    # y1 = (-3*2 + 4*3) + (0.5*1 + 2*4) = 6 + 8.5 = 14.5
    check(y, [9.0, 14.5])
    assert y.shape == (2,)


def test_omitted_input_is_zero():
    y = make_mimo().output(0.0, np.array([2.0, 3.0]))
    # C x = [1*2 + 2*3, -3*2 + 4*3] = [8, 6]
    check(y, [8.0, 6.0])


def test_zero_state_gives_feedthrough_only():
    y = make_mimo().output(0.0, [0.0, 0.0], [1.0, 4.0])
    # D u = [5*1 - 1*4, 0.5*1 + 2*4] = [1, 8.5]
    check(y, [1.0, 8.5])


def test_list_and_integer_inputs():
    y = make_mimo().output(0, [2, 3], [1, 4])
    # same arithmetic as the float case: [8 + 1, 6 + 8.5]
    check(y, [9.0, 14.5])


def test_siso():
    sys = StateSpace([[-2.0]], [[1.0]], [[3.0]], [[0.5]])
    y = sys.output(0.0, [4.0], [6.0])
    # 3*4 + 0.5*6 = 12 + 3 = 15
    check(y, [15.0])


def test_non_square_dimensions():
    sys = StateSpace(
        [[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -3.0]],
        [[1.0], [1.0], [1.0]],
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[7.0], [8.0]],
    )
    y = sys.output(0.0, [1.0, -1.0, 2.0], [0.5])
    # y0 = 1 - 2 + 6 + 7*0.5 = 8.5
    # y1 = 4 - 5 + 12 + 8*0.5 = 15
    check(y, [8.5, 15.0])


@pytest.mark.parametrize("dt", [True, 0.1, None])
def test_other_timebases(dt):
    y = make_mimo(dt).output(0.0, [2.0, 3.0], [1.0, 4.0])
    # y = C x + D u does not depend on dt: [8 + 1, 6 + 8.5]
    check(y, [9.0, 14.5])


def test_time_is_ignored():
    sys = make_mimo()
    for t in (-5.0, 0.0, 1e6):
        # [8 + 1, 6 + 8.5] at every time
        check(sys.output(t, [2.0, 3.0], [1.0, 4.0]), [9.0, 14.5])


def test_very_small_state_and_input():
    y = make_mimo().output(0.0, [2e-12, 3e-12], [1e-12, 4e-12])
    # [9, 14.5] * 1e-12
    check(y, [9e-12, 14.5e-12])


def test_very_large_state_and_input():
    y = make_mimo().output(0.0, [2e12, 3e12], [1e12, 4e12])
    # [9, 14.5] * 1e12
    check(y, [9e12, 14.5e12])


def test_very_small_output_matrices():
    sys = StateSpace(A, B, np.array(C) * 1e-12, np.array(D) * 1e-12)
    y = sys.output(0.0, [2.0, 3.0], [1.0, 4.0])
    # [9, 14.5] * 1e-12
    check(y, [9e-12, 14.5e-12])


def test_very_large_output_matrices():
    sys = StateSpace(A, B, np.array(C) * 1e12, np.array(D) * 1e12)
    y = sys.output(0.0, [2.0, 3.0], [1.0, 4.0])
    # [9, 14.5] * 1e12
    check(y, [9e12, 14.5e12])


def test_second_call_with_new_state():
    sys = make_mimo()
    u = [1.0, 4.0]
    # [8 + 1, 6 + 8.5]
    check(sys.output(0.0, [2.0, 3.0], u), [9.0, 14.5])
    # C x = [1 - 2, -3 - 4] = [-1, -7]; plus D u = [1, 8.5] -> [0 , 1.5]
    y = sys.output(0.0, [1.0, -1.0], u)
    assert y.size == 2
    # y0 is exactly zero: -1 + 1 = 0
    np.testing.assert_allclose(np.ravel(y), [0.0, 1.5], rtol=1e-9)


def test_second_call_with_new_input():
    sys = make_mimo()
    x = [2.0, 3.0]
    # [8 + 1, 6 + 8.5]
    check(sys.output(0.0, x, [1.0, 4.0]), [9.0, 14.5])
    # D u = [5*2 - 1*1, 0.5*2 + 2*1] = [9, 3]; plus [8, 6] -> [17, 9]
    check(sys.output(0.0, x, [2.0, 1.0]), [17.0, 9.0])


def test_input_not_remembered_when_omitted():
    sys = make_mimo()
    x = [2.0, 3.0]
    # [8 + 1, 6 + 8.5]
    check(sys.output(0.0, x, [1.0, 4.0]), [9.0, 14.5])
    # u omitted means zero: C x = [8, 6]
    check(sys.output(0.0, x), [8.0, 6.0])


def test_does_not_modify_arguments():
    x = np.array([2.0, 3.0])
    u = np.array([1.0, 4.0])
    make_mimo().output(0.0, x, u)
    np.testing.assert_array_equal(x, [2.0, 3.0])
    np.testing.assert_array_equal(u, [1.0, 4.0])


# LOOKS WRONG: the `output` docstring says "where A and B are the state-space matrices of the system", I would expect "C and D", since the formula given is y = C x + D u.

# NOT SETTLED: the return shape for a single-output system is only given as "ndarray"; should it be a length-1 1-D array or a squeezed 0-d array?
