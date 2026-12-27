import numpy as np
import pytest

import control.flatsys as fs
from control.flatsys.systraj import SystemTrajectory

# PolyFamily(N) with its default time scale has basis functions 1, t, ..., t^(N-1).
# The flat flag of each output is [z, z', z'', ...].


def _double_integrator():
    # Flat output z = position; x = [z, z'], u = z''
    def forward(x, u, params={}):
        return [np.array([x[0], x[1], u[0]])]

    def reverse(zflag, params={}):
        x = np.array([zflag[0][0], zflag[0][1]])
        u = np.array([zflag[0][2]])
        return x, u

    return fs.FlatSystem(forward, reverse, inputs=1, outputs=1, states=2)


def _cubic_trajectory():
    # z(t) = 1 + 2t + 3t^2 + 4t^3
    return SystemTrajectory(
        _double_integrator(), fs.PolyFamily(4),
        coeffs=[np.array([1.0, 2.0, 3.0, 4.0])], flaglen=[3])


def test_eval_returns_states_by_time_and_inputs_by_time():
    x, u = _cubic_trajectory().eval(np.array([0.0, 0.5, 1.0, 2.0, 3.0]))
    assert np.shape(x) == (2, 5)  # 2 states, 5 times
    assert np.shape(u) == (1, 5)  # 1 input, 5 times


def test_eval_cubic_values():
    x, u = _cubic_trajectory().eval(np.array([0.0, 1.0, 2.0]))
    # z: t=0: 1; t=1: 1+2+3+4 = 10; t=2: 1+4+12+32 = 49
    np.testing.assert_allclose(x[0], [1.0, 10.0, 49.0])
    # z' = 2+6t+12t^2: 2; 2+6+12 = 20; 2+12+48 = 62
    np.testing.assert_allclose(x[1], [2.0, 20.0, 62.0])
    # z'' = 6+24t: 6; 30; 54
    np.testing.assert_allclose(u[0], [6.0, 30.0, 54.0])


def test_eval_single_time_point():
    x, u = _cubic_trajectory().eval(np.array([0.5]))
    assert np.shape(x) == (2, 1)
    assert np.shape(u) == (1, 1)
    # z = 1+1+0.75+0.5 = 3.25; z' = 2+3+3 = 8
    np.testing.assert_allclose(x[:, 0], [3.25, 8.0])
    # z'' = 6+12 = 18
    np.testing.assert_allclose(u[:, 0], [18.0])


def test_eval_follows_order_of_time_list():
    x, u = _cubic_trajectory().eval(np.array([2.0, 0.0, 1.0, 1.0]))
    # same values as at t = 2, 0, 1, 1
    np.testing.assert_allclose(x[0], [49.0, 1.0, 10.0, 10.0])
    np.testing.assert_allclose(x[1], [62.0, 2.0, 20.0, 20.0])
    np.testing.assert_allclose(u[0], [54.0, 6.0, 30.0, 30.0])


def test_eval_repeated_calls_give_same_result():
    traj = _cubic_trajectory()
    times = np.array([0.0, 1.0])
    x1, u1 = traj.eval(times)
    x2, u2 = traj.eval(times)
    np.testing.assert_allclose(x1, x2)
    np.testing.assert_allclose(u1, u2)
    # z(1) = 10, z''(1) = 30
    assert x2[0, 1] == pytest.approx(10.0)
    assert u2[0, 1] == pytest.approx(30.0)


def test_eval_two_flat_outputs_with_different_flag_lengths():
    # Output 0: double integrator (x0, x1, u0); output 1: single integrator (x2, u1)
    def forward(x, u, params={}):
        return [np.array([x[0], x[1], u[0]]), np.array([x[2], u[1]])]

    def reverse(zflag, params={}):
        x = np.array([zflag[0][0], zflag[0][1], zflag[1][0]])
        u = np.array([zflag[0][2], zflag[1][1]])
        return x, u

    sys = fs.FlatSystem(forward, reverse, inputs=2, outputs=2, states=3)
    traj = SystemTrajectory(
        sys, fs.PolyFamily(3),
        coeffs=[np.array([1.0, 0.0, 2.0]), np.array([-1.0, 3.0, 0.5])],
        flaglen=[3, 2])
    x, u = traj.eval(np.array([0.0, 2.0]))
    assert np.shape(x) == (3, 2)
    assert np.shape(u) == (2, 2)
    # z0 = 1+2t^2: 1, 9
    np.testing.assert_allclose(x[0], [1.0, 9.0])
    # z0' = 4t: 0, 8
    np.testing.assert_allclose(x[1], [0.0, 8.0], atol=1e-12)
    # z1 = -1+3t+0.5t^2: -1, -1+6+2 = 7
    np.testing.assert_allclose(x[2], [-1.0, 7.0])
    # z0'' = 4: 4, 4
    np.testing.assert_allclose(u[0], [4.0, 4.0])
    # z1' = 3+t: 3, 5
    np.testing.assert_allclose(u[1], [3.0, 5.0])


def test_eval_uses_trajectory_params():
    # m z'' = u, so u = m z''
    def forward(x, u, params={}):
        return [np.array([x[0], x[1], u[0] / params["m"]])]

    def reverse(zflag, params={}):
        x = np.array([zflag[0][0], zflag[0][1]])
        u = np.array([params["m"] * zflag[0][2]])
        return x, u

    sys = fs.FlatSystem(forward, reverse, inputs=1, outputs=1, states=2)
    traj = SystemTrajectory(
        sys, fs.PolyFamily(3), coeffs=[np.array([0.0, 0.0, 1.5])],
        flaglen=[3], params={"m": 4.0})
    x, u = traj.eval(np.array([1.0, 2.0]))
    # z = 1.5t^2: 1.5, 6
    np.testing.assert_allclose(x[0], [1.5, 6.0])
    # z' = 3t: 3, 6
    np.testing.assert_allclose(x[1], [3.0, 6.0])
    # u = m z'' = 4*3 = 12
    np.testing.assert_allclose(u[0], [12.0, 12.0])


# NOT SETTLED: `flaglen` is described as "the number of derivatives of the flat output", so does it count the zeroth derivative (3 for [z, z', z'']) or not (2)?
