import numpy as np
import pytest

import control
from control.lti import LTI


# The continuous-time values below use the defining second-order form
# s^2 + 2*zeta*wn*s + wn^2, so for a pole p: wn = |p|, zeta = -Re(p)/|p|.
# Pole order is not documented, so results are sorted together by pole.
def _sorted_damp(sys):
    wn, zeta, poles = LTI.damp(sys)
    wn, zeta, poles = np.asarray(wn), np.asarray(zeta), np.asarray(poles)
    assert wn.shape == zeta.shape == poles.shape
    assert poles.ndim == 1
    order = np.lexsort((np.round(poles.imag, 8), np.round(poles.real, 8)))
    return wn[order], zeta[order], poles[order]


def _check(sys, exp_wn, exp_zeta, exp_poles):
    wn, zeta, poles = _sorted_damp(sys)
    assert poles.shape == (len(exp_poles),)
    np.testing.assert_allclose(poles, exp_poles, atol=1e-10)
    np.testing.assert_allclose(wn, exp_wn, atol=1e-10)
    np.testing.assert_allclose(zeta, exp_zeta, atol=1e-10)


def test_underdamped_second_order_transfer_function():
    sys = control.tf([25], [1, 6, 25])
    # s = (-6 +/- sqrt(36 - 100))/2 = -3 +/- 4j
    # wn = sqrt(25) = 5; zeta = 6/(2*5) = 0.6
    _check(sys, [5, 5], [0.6, 0.6], [-3 - 4j, -3 + 4j])


def test_first_order_system():
    sys = control.tf([1], [1, 4])
    # pole -4; wn = |-4| = 4; zeta = 4/4 = 1
    _check(sys, [4], [1], [-4])


def test_distinct_real_poles():
    sys = control.tf([1], [1, 7, 10])
    # (s + 5)(s + 2); wn = 5, 2; zeta = 5/5 = 1, 2/2 = 1
    _check(sys, [5, 2], [1, 1], [-5, -2])


def test_undamped_oscillator():
    sys = control.tf([1], [1, 0, 9])
    # poles +/- 3j; wn = 3; zeta = 0/3 = 0
    _check(sys, [3, 3], [0, 0], [-3j, 3j])


def test_state_space_mixed_poles():
    A = [[-3, 4, 0], [-4, -3, 0], [0, 0, -2]]
    sys = control.ss(A, [[1], [0], [1]], [[1, 0, 1]], 0)
    # block eigenvalues -3 +/- 4j: wn = sqrt(9 + 16) = 5, zeta = 3/5 = 0.6
    # eigenvalue -2: wn = 2, zeta = 2/2 = 1
    _check(sys, [5, 5, 2], [0.6, 0.6, 1], [-3 - 4j, -3 + 4j, -2])


def test_mimo_state_space_reports_each_pole():
    sys = control.ss(np.diag([-1.0, -10.0]), np.eye(2), np.eye(2),
                     np.zeros((2, 2)))
    # poles -10, -1; wn = 10, 1; zeta = 1, 1
    _check(sys, [10, 1], [1, 1], [-10, -1])


def test_repeated_poles_are_each_reported():
    sys = control.ss(np.diag([-2.0, -2.0]), [[1], [1]], [[1, 1]], 0)
    # pole -2 twice; wn = 2, 2; zeta = 1, 1
    _check(sys, [2, 2], [1, 1], [-2, -2])


@pytest.mark.parametrize("wn0, zeta0", [(0.01, 0.1), (2.0, 0.5), (1000.0, 0.9)])
def test_recovers_canonical_parameters(wn0, zeta0):
    sys = control.tf([wn0**2], [1, 2 * zeta0 * wn0, wn0**2])
    wn, zeta, poles = _sorted_damp(sys)
    # poles = -zeta0*wn0 -/+ j*wn0*sqrt(1 - zeta0^2)
    re = -zeta0 * wn0
    im = wn0 * np.sqrt(1 - zeta0**2)
    np.testing.assert_allclose(poles, [re - 1j * im, re + 1j * im], rtol=1e-8)
    np.testing.assert_allclose(wn, [wn0, wn0], rtol=1e-8)
    np.testing.assert_allclose(zeta, [zeta0, zeta0], rtol=1e-8)


def test_discrete_time_returns_system_pole_locations():
    sys = control.tf([1], [1, -1, 0.5], 0.1)
    # z = (1 +/- sqrt(1 - 2))/2 = 0.5 +/- 0.5j
    wn, zeta, poles = _sorted_damp(sys)
    np.testing.assert_allclose(poles, [0.5 - 0.5j, 0.5 + 0.5j], atol=1e-10)
    assert len(wn) == 2
    assert len(zeta) == 2

# NOT SETTLED: the documentation gives no formula for discrete-time systems; are wn and zeta computed from s = ln(z)/dt, and what dt applies when dt=True?
