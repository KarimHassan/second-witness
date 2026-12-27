import numpy as np
import pytest

import control
from control.lti import LTI


def _sorted_damp(sys):
    """Call damp() and order all three outputs by pole (real, then imaginary)."""
    wn, zeta, poles = sys.damp()
    wn = np.asarray(wn)
    zeta = np.asarray(zeta)
    poles = np.asarray(poles)
    assert wn.shape == zeta.shape == poles.shape
    order = np.lexsort((poles.imag, poles.real))
    return wn[order], zeta[order], poles[order]


def _check(sys, exp_wn, exp_zeta, exp_poles):
    wn, zeta, poles = _sorted_damp(sys)
    np.testing.assert_allclose(poles, exp_poles, rtol=1e-6)
    np.testing.assert_allclose(wn, exp_wn, rtol=1e-6)
    np.testing.assert_allclose(zeta, exp_zeta, rtol=1e-6)


def _ss(A):
    n = len(A)
    return control.ss(A, np.ones((n, 1)), np.ones((1, n)), 0)


def test_system_is_lti_instance():
    assert isinstance(control.tf([1], [1, 1]), LTI)
    assert isinstance(_ss([[-1.0]]), LTI)


def test_first_order_stable_pole():
    # 1/(s+4): p = -4, wn = |-4| = 4, zeta = 4/4 = 1
    _check(control.tf([1], [1, 4]), [4.0], [1.0], [-4.0])


def test_first_order_unstable_pole_has_negative_damping():
    # 1/(s-3): p = 3, wn = 3, zeta = -3/3 = -1
    _check(control.tf([1], [1, -3]), [3.0], [-1.0], [3.0])


def test_underdamped_second_order_tf():
    # s^2 + 6s + 25: p = -3 -/+ 4j, wn = sqrt(25) = 5, zeta = 3/5 = 0.6
    _check(control.tf([1], [1, 6, 25]),
           [5.0, 5.0], [0.6, 0.6], [-3 - 4j, -3 + 4j])


def test_overdamped_second_order_keeps_outputs_aligned():
    # (s+2)(s+8) = s^2 + 10s + 16: p = -8, -2; wn = 8, 2; zeta = 1, 1
    _check(control.tf([1], [1, 10, 16]), [8.0, 2.0], [1.0, 1.0], [-8.0, -2.0])


def test_mixed_real_and_complex_state_space():
    # block [[-3, 4], [-4, -3]]: p = -3 -/+ 4j, wn = 5, zeta = 3/5 = 0.6
    # block [-10]: p = -10, wn = 10, zeta = 1
    A = [[-3.0, 4.0, 0.0], [-4.0, -3.0, 0.0], [0.0, 0.0, -10.0]]
    _check(_ss(A), [10.0, 5.0, 5.0], [1.0, 0.6, 0.6],
           [-10.0, -3 - 4j, -3 + 4j])


def test_unstable_complex_pair():
    # [[1, 1], [-1, 1]]: p = 1 -/+ 1j, wn = sqrt(2), zeta = -1/sqrt(2)
    _check(_ss([[1.0, 1.0], [-1.0, 1.0]]),
           [np.sqrt(2)] * 2, [-1 / np.sqrt(2)] * 2, [1 - 1j, 1 + 1j])


def test_mimo_state_space():
    # A = diag(-1, -5): wn = 5, 1 (sorted by pole -5, -1); zeta = 1, 1
    sys = control.ss(np.diag([-1.0, -5.0]), np.eye(2), np.eye(2),
                     np.zeros((2, 2)))
    _check(sys, [5.0, 1.0], [1.0, 1.0], [-5.0, -1.0])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_state_space_extreme_scales(scale):
    # p = scale*(-3 -/+ 4j), wn = 5*scale, zeta = 3/5 = 0.6
    A = scale * np.array([[-3.0, 4.0], [-4.0, -3.0]])
    _check(_ss(A), [5 * scale] * 2, [0.6, 0.6],
           [scale * (-3 - 4j), scale * (-3 + 4j)])


@pytest.mark.parametrize("w0", [1e-11, 1e11])
def test_transfer_function_extreme_scales(w0):
    # s^2 + 2(0.6)w0 s + w0^2: p = w0*(-0.6 -/+ 0.8j), wn = w0, zeta = 0.6
    sys = control.tf([w0**2], [1.0, 1.2 * w0, w0**2])
    _check(sys, [w0, w0], [0.6, 0.6],
           [w0 * (-0.6 - 0.8j), w0 * (-0.6 + 0.8j)])


def test_widely_separated_poles():
    # diag(-1e-10, -1e10): wn = 1e10, 1e-10 (sorted by pole); zeta = 1, 1
    _check(_ss(np.diag([-1e-10, -1e10])),
           [1e10, 1e-10], [1.0, 1.0], [-1e10, -1e-10])


def test_repeated_call_on_same_object():
    # p = -3 -/+ 4j, wn = 5, zeta = 0.6 on both calls
    sys = control.tf([1], [1, 6, 25])
    for _ in range(2):
        _check(sys, [5.0, 5.0], [0.6, 0.6], [-3 - 4j, -3 + 4j])


def test_second_system_with_changed_dynamics():
    # first: s^2 + 6s + 25 gives wn = 5, zeta = 3/5 = 0.6
    _check(control.tf([1], [1, 6, 25]),
           [5.0, 5.0], [0.6, 0.6], [-3 - 4j, -3 + 4j])
    # second: s^2 + 8s + 25 gives p = -4 -/+ 3j, wn = 5, zeta = 4/5 = 0.8
    _check(control.tf([1], [1, 8, 25]),
           [5.0, 5.0], [0.8, 0.8], [-4 - 3j, -4 + 3j])

# NOT SETTLED: for discrete-time systems (including dt=True), are wn and zeta computed from the z-plane poles or from s = ln(z)/dt, and are the returned poles z or s?
