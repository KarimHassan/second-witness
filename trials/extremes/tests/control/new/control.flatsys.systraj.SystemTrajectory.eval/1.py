import numpy as np
import pytest

import control.flatsys as fs
from control.flatsys.systraj import SystemTrajectory


def _siso_system():
    # Flat output z; state x = (z, z'), input u = z'' + k z' (k defaults to 0)
    def forward(x, u, params=None):
        k = (params or {}).get('k', 0.0)
        return [np.array([x[0], x[1], u[0] - k * x[1]])]

    def reverse(zflag, params=None):
        k = (params or {}).get('k', 0.0)
        x = np.array([zflag[0][0], zflag[0][1]])
        u = np.array([zflag[0][2] + k * zflag[0][1]])
        return x, u

    return fs.FlatSystem(forward, reverse, inputs=1, outputs=1, states=2)


def _mimo_system():
    # z1 has flag (z1, z1'), z2 has flag (z2, z2', z2'')
    # x = (z1, z2, z2'), u = (z1', z2'')
    def forward(x, u, params=None):
        return [np.array([x[0], u[0]]), np.array([x[1], x[2], u[1]])]

    def reverse(zflag, params=None):
        x = np.array([zflag[0][0], zflag[1][0], zflag[1][1]])
        u = np.array([zflag[0][1], zflag[1][2]])
        return x, u

    return fs.FlatSystem(forward, reverse, inputs=2, outputs=2, states=3)


def _siso_traj(coeffs, params=None):
    return SystemTrajectory(
        _siso_system(), fs.PolyFamily(len(coeffs)),
        coeffs=[np.array(coeffs, dtype=float)], flaglen=[3], params=params)


def _check(got, expected):
    expected = np.array(expected, dtype=float)
    assert np.shape(got) == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_quadratic_state_and_input():
    # z = 1 + 2t + 3t^2, z' = 2 + 6t, z'' = 6
    x, u = _siso_traj([1, 2, 3]).eval(np.array([0.5, 1.0, 2.0]))
    _check(x, [[2.75, 6.0, 17.0],   # 1+1+0.75, 1+2+3, 1+4+12
               [5.0, 8.0, 14.0]])   # 2+3, 2+6, 2+12
    _check(u, [[6.0, 6.0, 6.0]])    # 2*3


def test_cubic_with_negative_coefficient():
    # z = 2 - t + t^3, z' = -1 + 3t^2, z'' = 6t
    x, u = _siso_traj([2, -1, 0, 1]).eval(np.array([1.0, 2.0, 3.0]))
    _check(x, [[2.0, 8.0, 26.0],    # 2-1+1, 2-2+8, 2-3+27
               [2.0, 11.0, 26.0]])  # -1+3, -1+12, -1+27
    _check(u, [[6.0, 12.0, 18.0]])  # 6t


def test_single_time_point():
    # z = 1 + 2t + 3t^2 at t = 3
    x, u = _siso_traj([1, 2, 3]).eval(np.array([3.0]))
    _check(x, [[34.0], [20.0]])     # 1+6+27, 2+18
    _check(u, [[6.0]])


def test_two_flat_outputs():
    # z1 = 1 + 4t; z2 = 2 + t + 5t^2
    traj = SystemTrajectory(
        _mimo_system(), fs.PolyFamily(3),
        coeffs=[np.array([1.0, 4.0, 0.0]), np.array([2.0, 1.0, 5.0])],
        flaglen=[2, 3])
    x, u = traj.eval(np.array([1.0, 2.0]))
    _check(x, [[5.0, 9.0],          # 1+4, 1+8
               [8.0, 24.0],         # 2+1+5, 2+2+20
               [11.0, 21.0]])       # 1+10, 1+20
    _check(u, [[4.0, 4.0],          # z1' = 4
               [10.0, 10.0]])       # z2'' = 2*5


def test_parameters_reach_the_flat_map():
    # z' = 2+6t = (5, 8); u = z'' + k z' with k = 2
    x, u = _siso_traj([1, 2, 3], params={'k': 2.0}).eval(np.array([0.5, 1.0]))
    _check(x, [[2.75, 6.0], [5.0, 8.0]])
    _check(u, [[16.0, 22.0]])       # 6+2*5, 6+2*8


def test_very_small_coefficients():
    # z = 1e-12 (1 + 2t + 3t^2)
    x, u = _siso_traj([1e-12, 2e-12, 3e-12]).eval(np.array([0.5, 2.0]))
    _check(x, [[2.75e-12, 17e-12],  # 1e-12*(2.75, 17)
               [5e-12, 14e-12]])    # 1e-12*(5, 14)
    _check(u, [[6e-12, 6e-12]])


def test_very_large_coefficients():
    # z = 1e12 (1 + 2t + 3t^2)
    x, u = _siso_traj([1e12, 2e12, 3e12]).eval(np.array([0.5, 2.0]))
    _check(x, [[2.75e12, 17e12],    # 1e12*(2.75, 17)
               [5e12, 14e12]])      # 1e12*(5, 14)
    _check(u, [[6e12, 6e12]])


def test_very_small_times():
    # z = 3t^2, z' = 6t, z'' = 6
    x, u = _siso_traj([0, 0, 3]).eval(np.array([1e-12, 2e-12]))
    _check(x, [[3e-24, 12e-24],     # 3*(1e-24, 4e-24)
               [6e-12, 12e-12]])    # 6t
    _check(u, [[6.0, 6.0]])


def test_very_large_times():
    # z = 3t^2, z' = 6t, z'' = 6
    x, u = _siso_traj([0, 0, 3]).eval(np.array([1e12, 2e12]))
    _check(x, [[3e24, 12e24],       # 3*(1e24, 4e24)
               [6e12, 12e12]])      # 6t
    _check(u, [[6.0, 6.0]])


def test_second_call_with_new_times():
    traj = _siso_traj([1, 2, 3])
    traj.eval(np.array([0.5, 1.0]))
    x, u = traj.eval(np.array([2.0, 3.0, 4.0]))
    _check(x, [[17.0, 34.0, 57.0],  # 1+4+12, 1+6+27, 1+8+48
               [14.0, 20.0, 26.0]]) # 2+6t
    _check(u, [[6.0, 6.0, 6.0]])


# LOOKS WRONG: `flaglen` is described as "the number of derivatives of the flat output", but I would expect the flag length, counting the output itself (highest derivative order + 1), because the flag holds z as well as its derivatives; these tests assume the flag length.
