import numpy as np
import pytest

from control.statesp import StateSpace

A = [[-1.0, 0.0], [0.0, -2.0]]
B = [[1.0], [1.0]]
C = [[1.0, 2.0], [3.0, 4.0]]
D = [[5.0], [6.0]]


def make_system(dt=0):
    return StateSpace(A, B, C, D, dt)


def check(got, expected):
    assert isinstance(got, np.ndarray)
    assert got.size == len(expected)
    np.testing.assert_allclose(got.reshape(-1), expected, rtol=1e-6, atol=0)


def test_output_is_cx_plus_du():
    got = make_system().output(0.0, [1.0, -1.0], [2.0])
    # y1 = 1*1 + 2*(-1) + 5*2 = 9
    # y2 = 3*1 + 4*(-1) + 6*2 = 11
    check(got, [9.0, 11.0])


def test_output_with_omitted_input_uses_zero_input():
    got = make_system().output(0.0, [1.0, -1.0])
    # y1 = 1*1 + 2*(-1) = -1
    # y2 = 3*1 + 4*(-1) = -1
    check(got, [-1.0, -1.0])


def test_output_multiple_inputs_and_outputs():
    sys = StateSpace(
        -np.eye(3),
        np.ones((3, 2)),
        [[1.0, 0.0, 2.0], [0.0, -1.0, 3.0]],
        [[1.0, 2.0], [3.0, 4.0]],
    )
    got = sys.output(0.0, np.array([2.0, 3.0, 4.0]), np.array([5.0, -1.0]))
    # y1 = (1*2 + 0*3 + 2*4) + (1*5 + 2*(-1)) = 10 + 3 = 13
    # y2 = (0*2 - 1*3 + 3*4) + (3*5 + 4*(-1)) = 9 + 11 = 20
    check(got, [13.0, 20.0])


@pytest.mark.parametrize("t", [-10.0, 0.0, 3.5, 1e6])
def test_output_does_not_depend_on_time(t):
    got = make_system().output(t, [1.0, -1.0], [2.0])
    # y = [1 - 2 + 10, 3 - 4 + 12] = [9, 11]
    check(got, [9.0, 11.0])


@pytest.mark.parametrize("dt", [True, 0.1])
def test_output_discrete_time(dt):
    got = make_system(dt).output(0, [1.0, -1.0], [2.0])
    # y = [1 - 2 + 10, 3 - 4 + 12] = [9, 11]
    check(got, [9.0, 11.0])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_output_scaled_state_and_input(scale):
    got = make_system().output(
        0.0, [1.0 * scale, -1.0 * scale], [2.0 * scale])
    # y = scale * [1 - 2 + 10, 3 - 4 + 12] = scale * [9, 11]
    check(got, [9.0 * scale, 11.0 * scale])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_output_scaled_c_and_d(scale):
    sys = StateSpace(A, B, np.array(C) * scale, np.array(D) * scale)
    got = sys.output(0.0, [1.0, -1.0], [2.0])
    # y = scale * [1 - 2 + 10, 3 - 4 + 12] = scale * [9, 11]
    check(got, [9.0 * scale, 11.0 * scale])


def test_output_second_call_with_new_state():
    sys = make_system()
    first = sys.output(0.0, [1.0, -1.0], [2.0])
    second = sys.output(0.0, [3.0, 1.0], [2.0])
    # first = [1 - 2 + 10, 3 - 4 + 12] = [9, 11]
    check(first, [9.0, 11.0])
    # second = [3 + 2 + 10, 9 + 4 + 12] = [15, 25]
    check(second, [15.0, 25.0])


def test_output_second_call_with_new_input():
    sys = make_system()
    sys.output(0.0, [1.0, -1.0], [2.0])
    got = sys.output(0.0, [1.0, -1.0], [-3.0])
    # y = [1 - 2 - 15, 3 - 4 - 18] = [-16, -19]
    check(got, [-16.0, -19.0])


def test_output_omitted_input_after_given_input_is_zero():
    sys = make_system()
    sys.output(0.0, [1.0, -1.0], [2.0])
    got = sys.output(0.0, [1.0, -1.0])
    # y = C x = [1 - 2, 3 - 4] = [-1, -1]
    check(got, [-1.0, -1.0])


# LOOKS WRONG: the `output` docstring says "where A and B are the state-space matrices of the system", expected "C and D", since the equation is y = C x + D u.

# NOT SETTLED: the shape of the returned array is not stated; for a single-output system, should `output` return shape (1,) or a squeezed 0-d array?
