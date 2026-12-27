import numpy as np
import pytest

from control.statesp import StateSpace

A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0], [7.0, 8.0]]
C = [[1.0, 0.0]]
D = [[9.0, 10.0]]


def make_sys(dt=0, A_=A, B_=B):
    return StateSpace(A_, B_, C, D, dt)


def check(got, expected):
    assert isinstance(got, np.ndarray)
    # ravel: the documentation does not state the shape of the returned array
    np.testing.assert_allclose(np.ravel(got), expected, rtol=1e-6, atol=0)


def test_continuous_state_and_input():
    got = make_sys().dynamics(0.0, [1.0, 2.0], [3.0, 4.0])
    # Ax = [1*1+2*2, 3*1+4*2] = [5, 11]
    # Bu = [5*3+6*4, 7*3+8*4] = [39, 53]
    # sum = [44, 64]
    check(got, [44.0, 64.0])


def test_input_omitted_is_zero():
    got = make_sys().dynamics(0.0, [1.0, 2.0])
    # Ax + B*0 = [1*1+2*2, 3*1+4*2] = [5, 11]
    check(got, [5.0, 11.0])


@pytest.mark.parametrize("dt", [True, 0.1, 5.0, None])
def test_other_timebases_use_same_formula(dt):
    got = make_sys(dt).dynamics(0.0, [1.0, 2.0], [3.0, 4.0])
    # A x + B u = [5+39, 11+53] = [44, 64], with no scaling by dt
    check(got, [44.0, 64.0])


@pytest.mark.parametrize("t", [-5.0, 0.0, 2.5, 1e6])
def test_time_is_ignored(t):
    got = make_sys().dynamics(t, [1.0, 2.0], [3.0, 4.0])
    # [5+39, 11+53] = [44, 64] for every t
    check(got, [44.0, 64.0])


def test_three_states_one_input():
    sys = StateSpace(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-6.0, -11.0, -6.0]],
        [[0.0], [0.0], [1.0]],
        [[1.0, 0.0, 0.0]],
        [[0.0]],
    )
    got = sys.dynamics(0.0, [1.0, -1.0, 2.0], [3.0])
    # row 1: x2 = -1
    # row 2: x3 = 2
    # row 3: -6*1 - 11*(-1) - 6*2 + 3 = -6 + 11 - 12 + 3 = -4
    check(got, [-1.0, 2.0, -4.0])


def test_very_small_state_and_input():
    got = make_sys().dynamics(0.0, [1e-12, 2e-12], [3e-12, 4e-12])
    # 1e-12 * [44, 64]
    check(got, [44e-12, 64e-12])


def test_very_large_state_and_input():
    got = make_sys().dynamics(0.0, [1e12, 2e12], [3e12, 4e12])
    # 1e12 * [44, 64]
    check(got, [44e12, 64e12])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scaled_system_matrices(scale):
    sys = make_sys(A_=np.array(A) * scale, B_=np.array(B) * scale)
    got = sys.dynamics(0.0, [1.0, 2.0], [3.0, 4.0])
    # (scale*A) x + (scale*B) u = scale * [44, 64]
    check(got, [44.0 * scale, 64.0 * scale])


def test_second_call_with_new_state():
    sys = make_sys()
    first = sys.dynamics(0.0, [1.0, 2.0], [3.0, 4.0])
    second = sys.dynamics(0.0, [2.0, -1.0], [3.0, 4.0])
    # Ax = [2-2, 6-4] = [0, 2]; plus Bu = [39, 53] gives [39, 55]
    check(second, [39.0, 55.0])
    # the earlier result is still [44, 64]
    check(first, [44.0, 64.0])


def test_second_call_with_new_input():
    sys = make_sys()
    sys.dynamics(0.0, [1.0, 2.0], [3.0, 4.0])
    got = sys.dynamics(0.0, [1.0, 2.0], [1.0, -1.0])
    # Bu = [5-6, 7-8] = [-1, -1]; plus Ax = [5, 11] gives [4, 10]
    check(got, [4.0, 10.0])


def test_second_call_without_input_does_not_reuse_previous_input():
    sys = make_sys()
    sys.dynamics(0.0, [1.0, 2.0], [3.0, 4.0])
    got = sys.dynamics(0.0, [1.0, 2.0])
    # u is zero again, so only Ax = [5, 11]
    check(got, [5.0, 11.0])


def test_second_call_after_changing_state_array_in_place():
    sys = make_sys()
    x = np.array([1.0, 2.0])
    u = np.array([3.0, 4.0])
    sys.dynamics(0.0, x, u)
    x[0] = 2.0
    got = sys.dynamics(0.0, x, u)
    # x = [2, 2]: Ax = [2+4, 6+8] = [6, 14]; plus [39, 53] gives [45, 67]
    check(got, [45.0, 67.0])

# NOT SETTLED: the shape of the returned ndarray is not stated (especially for column-vector x or u), so should it always be one-dimensional with length nstates?
