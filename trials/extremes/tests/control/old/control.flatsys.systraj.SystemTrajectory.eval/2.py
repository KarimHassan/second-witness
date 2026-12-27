import numpy as np
import pytest

import control.flatsys as fs
from control.flatsys.systraj import SystemTrajectory


def _double_integrator():
    def forward(x, u, params=None):
        return [np.array([x[0], x[1], u[0]])]

    def reverse(zflag, params=None):
        x = np.array([zflag[0][0], zflag[0][1]])
        u = np.array([zflag[0][2]])
        return x, u

    return fs.flatsys(forward, reverse, inputs=1, outputs=1, states=2)


def _two_input_system():
    def forward(x, u, params=None):
        return [np.array([x[0], u[0]]), np.array([x[1], x[2], u[1]])]

    def reverse(zflag, params=None):
        x = np.array([zflag[0][0], zflag[1][0], zflag[1][1]])
        u = np.array([zflag[0][1], zflag[1][2]])
        return x, u

    return fs.flatsys(forward, reverse, inputs=2, outputs=2, states=3)


def _cubic_trajectory():
    # z(t) = 1 + 2t + 3t^2 + 4t^3
    return SystemTrajectory(
        _double_integrator(), fs.PolyFamily(4),
        coeffs=[np.array([1.0, 2.0, 3.0, 4.0])], flaglen=[3])


def test_cubic_states_and_input():
    x, u = _cubic_trajectory().eval(np.array([0.0, 0.5, 1.0, 2.0]))
    expected_x = np.array([
        # z: 1; 1+1+0.75+0.5=3.25; 1+2+3+4=10; 1+4+12+32=49
        [1.0, 3.25, 10.0, 49.0],
        # z' = 2+6t+12t^2: 2; 2+3+3=8; 2+6+12=20; 2+12+48=62
        [2.0, 8.0, 20.0, 62.0],
    ])
    # z'' = 6+24t: 6; 18; 30; 54
    expected_u = np.array([[6.0, 18.0, 30.0, 54.0]])
    np.testing.assert_allclose(x, expected_x)
    np.testing.assert_allclose(u, expected_u)


def test_output_shapes():
    x, u = _cubic_trajectory().eval(np.linspace(0.0, 1.0, 7))
    assert x.shape == (2, 7)  # 2 states, 7 times
    assert u.shape == (1, 7)  # 1 input, 7 times


def test_single_time_gives_2d_arrays():
    x, u = _cubic_trajectory().eval(np.array([1.0]))
    assert x.shape == (2, 1)
    assert u.shape == (1, 1)
    np.testing.assert_allclose(x, [[10.0], [20.0]])  # 1+2+3+4; 2+6+12
    np.testing.assert_allclose(u, [[30.0]])  # 6+24


def test_unsorted_and_repeated_times_keep_order():
    x, u = _cubic_trajectory().eval(np.array([2.0, 0.0, 2.0]))
    # values at t=2: 49, 62, 54; at t=0: 1, 2, 6
    np.testing.assert_allclose(x, [[49.0, 1.0, 49.0], [62.0, 2.0, 62.0]])
    np.testing.assert_allclose(u, [[54.0, 6.0, 54.0]])


def test_integer_times_do_not_truncate():
    traj = SystemTrajectory(
        _double_integrator(), fs.PolyFamily(3),
        coeffs=[np.array([0.5, 0.25, 0.125])], flaglen=[3])
    x, u = traj.eval(np.array([0, 1]))
    # z: 0.5; 0.5+0.25+0.125=0.875.  z' = 0.25+0.25t: 0.25; 0.5
    np.testing.assert_allclose(x, [[0.5, 0.875], [0.25, 0.5]])
    # z'' = 2*0.125 = 0.25
    np.testing.assert_allclose(u, [[0.25, 0.25]])


def test_repeated_evaluation_is_consistent():
    traj = _cubic_trajectory()
    traj.eval(np.array([0.5]))
    x, u = traj.eval(np.array([0.5]))
    np.testing.assert_allclose(x, [[3.25], [8.0]])  # 1+1+0.75+0.5; 2+3+3
    np.testing.assert_allclose(u, [[18.0]])  # 6+12


def test_two_flat_outputs():
    # z1 = 1 - t + 2t^2, z2 = 3t + t^2
    traj = SystemTrajectory(
        _two_input_system(), fs.PolyFamily(3),
        coeffs=[np.array([1.0, -1.0, 2.0]), np.array([0.0, 3.0, 1.0])],
        flaglen=[2, 3])
    x, u = traj.eval(np.array([1.0, 2.0]))
    expected_x = np.array([
        [2.0, 7.0],   # z1: 1-1+2; 1-2+8
        [4.0, 10.0],  # z2: 3+1; 6+4
        [5.0, 7.0],   # z2' = 3+2t: 5; 7
    ])
    expected_u = np.array([
        [3.0, 7.0],  # z1' = -1+4t: 3; 7
        [2.0, 2.0],  # z2'' = 2
    ])
    np.testing.assert_allclose(x, expected_x)
    np.testing.assert_allclose(u, expected_u)


def test_trajectory_params_are_used():
    def forward(x, u, params):
        return [np.array([x[0], x[1], params['gain'] * u[0]])]

    def reverse(zflag, params):
        x = np.array([zflag[0][0], zflag[0][1]])
        u = np.array([zflag[0][2] / params['gain']])
        return x, u

    sys = fs.flatsys(forward, reverse, inputs=1, outputs=1, states=2)
    traj = SystemTrajectory(
        sys, fs.PolyFamily(4), coeffs=[np.array([1.0, 2.0, 3.0, 4.0])],
        flaglen=[3], params={'gain': 3.0})
    x, u = traj.eval(np.array([0.0, 1.0]))
    np.testing.assert_allclose(x, [[1.0, 10.0], [2.0, 20.0]])
    np.testing.assert_allclose(u, [[2.0, 10.0]])  # 6/3; 30/3

# NOT SETTLED: `flaglen` is called "the number of derivatives", so does it count the zeroth derivative (3 for z, z', z'') or not (2)?
