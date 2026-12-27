import numpy as np
import pytest

from control.flatsys import FlatSystem, PolyFamily
from control.flatsys.systraj import SystemTrajectory


def _di_forward(x, u, params):
    m = params.get("m", 1.0)
    return [np.array([x[0], x[1], u[0] / m])]


def _di_reverse(zflag, params):
    # Mass m on a line: x = (z, z'), u = m z''
    m = params.get("m", 1.0)
    x = np.array([zflag[0][0], zflag[0][1]])
    u = np.array([m * zflag[0][2]])
    return x, u


def _make_traj(coeffs=(1.0, 2.0, 3.0), T=1.0, params=None):
    sys = FlatSystem(_di_forward, _di_reverse, inputs=1, states=2)
    basis = PolyFamily(len(coeffs), T=T)
    return SystemTrajectory(
        sys, basis, coeffs=[np.array(coeffs)], flaglen=[3],
        params={} if params is None else params)


def _check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_quadratic_states_and_input():
    x, u = _make_traj().eval(np.array([0.5, 1.0, 2.0]))
    # z = 1 + 2t + 3t^2: 1+1+0.75=2.75, 1+2+3=6, 1+4+12=17
    # z' = 2 + 6t: 5, 8, 14
    _check(x, [[2.75, 6.0, 17.0], [5.0, 8.0, 14.0]])
    # u = z'' = 2*3 = 6
    _check(u, [[6.0, 6.0, 6.0]])


def test_single_time_point_gives_2d_arrays():
    x, u = _make_traj().eval(np.array([1.0]))
    assert x.shape == (2, 1)
    assert u.shape == (1, 1)
    # z = 1+2+3 = 6, z' = 2+6 = 8, u = 6
    _check(x, [[6.0], [8.0]])
    _check(u, [[6.0]])


def test_basis_time_scale():
    x, u = _make_traj(T=2.0).eval(np.array([1.0, 4.0]))
    # s = t/2 = 0.5, 2
    # z = 1 + 2s + 3s^2: 2.75, 17
    # z' = (2 + 6s)/2: 2.5, 7
    _check(x, [[2.75, 17.0], [2.5, 7.0]])
    # z'' = 6/4 = 1.5
    _check(u, [[1.5, 1.5]])


def test_params_are_used():
    x, u = _make_traj(params={"m": 4.0}).eval(np.array([1.0]))
    _check(x, [[6.0], [8.0]])
    # u = m z'' = 4*6 = 24
    _check(u, [[24.0]])


def test_two_flat_outputs():
    def forward(x, u, params):
        return [np.array([x[0], u[0]]), np.array([x[1], u[1]])]

    def reverse(zflag, params):
        x = np.array([zflag[0][0], zflag[1][0]])
        u = np.array([zflag[0][1], zflag[1][1]])
        return x, u

    sys = FlatSystem(forward, reverse, inputs=2, states=2)
    traj = SystemTrajectory(
        sys, PolyFamily(3),
        coeffs=[np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])],
        flaglen=[2, 2])
    x, u = traj.eval(np.array([1.0, 2.0]))
    # z1 = 1+2t+3t^2: 6, 17 ; z2 = 4+5t+6t^2: 15, 38
    _check(x, [[6.0, 17.0], [15.0, 38.0]])
    # z1' = 2+6t: 8, 14 ; z2' = 5+12t: 17, 29
    _check(u, [[8.0, 14.0], [17.0, 29.0]])


def test_very_small_coefficients():
    x, u = _make_traj(coeffs=(1e-12, 2e-12, 3e-12)).eval(np.array([1.0, 2.0]))
    # z = (6, 17)e-12, z' = (8, 14)e-12, u = 6e-12
    _check(x, [[6e-12, 17e-12], [8e-12, 14e-12]])
    _check(u, [[6e-12, 6e-12]])


def test_very_large_coefficients():
    x, u = _make_traj(coeffs=(1e12, 2e12, 3e12)).eval(np.array([1.0, 2.0]))
    # z = (6, 17)e12, z' = (8, 14)e12, u = 6e12
    _check(x, [[6e12, 17e12], [8e12, 14e12]])
    _check(u, [[6e12, 6e12]])


def test_very_long_time_scale_gives_small_derivatives():
    x, u = _make_traj(T=1e6).eval(np.array([1e6, 2e6]))
    # s = 1, 2: z = 6, 17 ; z' = (8, 14)/1e6 ; z'' = 6/1e12
    _check(x, [[6.0, 17.0], [8e-6, 14e-6]])
    _check(u, [[6e-12, 6e-12]])


def test_very_short_time_scale_gives_large_derivatives():
    x, u = _make_traj(T=1e-6).eval(np.array([1e-6, 2e-6]))
    # s = 1, 2: z = 6, 17 ; z' = (8, 14)*1e6 ; z'' = 6*1e12
    _check(x, [[6.0, 17.0], [8e6, 14e6]])
    _check(u, [[6e12, 6e12]])


def test_second_call_with_new_times():
    traj = _make_traj()
    traj.eval(np.array([0.5, 1.0, 2.0]))
    times = np.array([3.0, 4.0])
    x, u = traj.eval(times)
    # z = 1+6+27=34, 1+8+48=57 ; z' = 20, 26 ; u = 6
    _check(x, [[34.0, 57.0], [20.0, 26.0]])
    _check(u, [[6.0, 6.0]])
    x_new, u_new = _make_traj().eval(times)
    _check(x, x_new)
    _check(u, u_new)


# LOOKS WRONG: flaglen is documented as "the number of derivatives of the flat output", I would expect "the number of derivatives including the zeroth (highest order + 1)", since a system using z, z' and z'' needs flaglen 3, not 2.
