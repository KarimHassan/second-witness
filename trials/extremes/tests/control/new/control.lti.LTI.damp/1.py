import numpy as np
import pytest

import control as ct
from control.lti import LTI


def _damp_sorted(sys):
    assert isinstance(sys, LTI)
    wn, zeta, poles = sys.damp()
    wn, zeta, poles = np.asarray(wn), np.asarray(zeta), np.asarray(poles)
    assert wn.shape == zeta.shape == poles.shape
    assert poles.ndim == 1
    # Pole order is not documented; reorder all three arrays together.
    order = np.lexsort((poles.imag, poles.real))
    return wn[order], zeta[order], poles[order]


def _ss(A, dt=0):
    n = len(A)
    return ct.ss(A, np.ones((n, 1)), np.ones((1, n)), 0, dt)


def _check(sys, exp_wn, exp_zeta, exp_poles):
    wn, zeta, poles = _damp_sorted(sys)
    np.testing.assert_allclose(poles, exp_poles, rtol=1e-6)
    np.testing.assert_allclose(wn, exp_wn, rtol=1e-6)
    np.testing.assert_allclose(zeta, exp_zeta, rtol=1e-6)


def test_underdamped_transfer_function():
    # s^2 + 6s + 25: poles -3 -/+ 4j
    # wn = sqrt(3^2 + 4^2) = 5; zeta = 3/5 = 0.6
    sys = ct.tf([1], [1, 6, 25])
    _check(sys, [5, 5], [0.6, 0.6], [-3 - 4j, -3 + 4j])


def test_distinct_real_stable_poles():
    # (s + 2)(s + 10) = s^2 + 12s + 20
    # sorted poles -10, -2; wn = 10, 2; zeta = 10/10 = 1, 2/2 = 1
    sys = ct.tf([1], [1, 12, 20])
    _check(sys, [10, 2], [1, 1], [-10, -2])


def test_unstable_complex_poles_have_negative_damping():
    # A = [[3, 4], [-4, 3]]: poles 3 -/+ 4j
    # wn = 5; zeta = -3/5 = -0.6
    sys = _ss([[3, 4], [-4, 3]])
    _check(sys, [5, 5], [-0.6, -0.6], [3 - 4j, 3 + 4j])


def test_unstable_real_pole():
    # pole +7: wn = 7; zeta = -7/7 = -1
    sys = _ss([[7]])
    _check(sys, [7], [-1], [7])


def test_undamped_poles():
    # s^2 + 4: poles -/+ 2j; wn = 2; zeta = 0/2 = 0
    wn, zeta, poles = _damp_sorted(_ss([[0, 2], [-2, 0]]))
    np.testing.assert_allclose(poles, [-2j, 2j], rtol=1e-6)
    np.testing.assert_allclose(wn, [2, 2], rtol=1e-6)
    # expected value is exactly zero, so an absolute tolerance is needed
    np.testing.assert_allclose(zeta, [0, 0], rtol=0, atol=1e-12)


def test_mixed_real_and_complex_poles():
    # block diagonal: pole -8 and poles -3 -/+ 4j
    # sorted: -8, -3-4j, -3+4j; wn = 8, 5, 5; zeta = 1, 0.6, 0.6
    sys = _ss([[-8, 0, 0], [0, -3, 4], [0, -4, -3]])
    _check(sys, [8, 5, 5], [1, 0.6, 0.6], [-8, -3 - 4j, -3 + 4j])


def test_very_small_natural_frequency():
    # poles (-3 -/+ 4j)e-12: wn = 5e-12; zeta = 3/5 = 0.6
    w = 1e-12
    sys = _ss([[-3 * w, 4 * w], [-4 * w, -3 * w]])
    _check(sys, [5e-12, 5e-12], [0.6, 0.6],
           [-3e-12 - 4e-12j, -3e-12 + 4e-12j])


def test_very_large_natural_frequency():
    # poles (-3 -/+ 4j)e12: wn = 5e12; zeta = 3/5 = 0.6
    w = 1e12
    sys = _ss([[-3 * w, 4 * w], [-4 * w, -3 * w]])
    _check(sys, [5e12, 5e12], [0.6, 0.6],
           [-3e12 - 4e12j, -3e12 + 4e12j])


def test_very_small_damping_ratio():
    # poles -1e-12 -/+ 1j: wn = sqrt(1 + 1e-24) = 1
    # zeta = 1e-12 / 1 = 1e-12
    sys = _ss([[-1e-12, 1], [-1, -1e-12]])
    _check(sys, [1, 1], [1e-12, 1e-12], [-1e-12 - 1j, -1e-12 + 1j])


def test_widely_separated_real_poles():
    # poles -1e12 and -1e-12: wn = 1e12, 1e-12; zeta = 1, 1
    sys = _ss([[-1e-12, 0], [0, -1e12]])
    _check(sys, [1e12, 1e-12], [1, 1], [-1e12, -1e-12])


def test_discrete_time_pole_locations():
    # diagonal A: z-plane poles are -0.25 and 0.5
    _, _, poles = _damp_sorted(_ss([[0.5, 0], [0, -0.25]], dt=0.1))
    np.testing.assert_allclose(poles, [-0.25, 0.5], rtol=1e-6)


def test_repeated_call_gives_same_result():
    # poles -3 -/+ 4j: wn = 5; zeta = 0.6, on both calls
    sys = ct.tf([1], [1, 6, 25])
    for _ in range(2):
        _check(sys, [5, 5], [0.6, 0.6], [-3 - 4j, -3 + 4j])


# NOT SETTLED: how wn and zeta are defined for discrete-time systems (including dt=True), since only z-plane "pole locations" are named; should they come from s = ln(z)/dt, and if so what dt applies when it is unspecified?
