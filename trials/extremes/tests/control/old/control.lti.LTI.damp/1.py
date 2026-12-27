import numpy as np
import pytest

import control
from control.lti import LTI


def _damp_sorted(sys):
    """Call damp and apply one common ordering (by real, then imaginary part).

    The documentation does not state a pole order, so the three arrays are
    permuted together, which keeps each wn and zeta paired with its pole.
    """
    wn, zeta, poles = sys.damp()
    wn = np.asarray(wn)
    zeta = np.asarray(zeta)
    poles = np.asarray(poles)
    assert wn.shape == zeta.shape == poles.shape
    assert poles.ndim == 1
    order = np.lexsort((np.round(poles.imag, 6), np.round(poles.real, 6)))
    return wn[order], zeta[order], poles[order]


def _check(sys, exp_poles, exp_wn, exp_zeta):
    wn, zeta, poles = _damp_sorted(sys)
    assert poles.shape == (len(exp_poles),)
    np.testing.assert_allclose(poles, exp_poles, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(wn, exp_wn, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(zeta, exp_zeta, rtol=1e-8, atol=1e-8)


def test_damp_returns_three_arrays_one_entry_per_pole():
    sys = control.tf([1], [1, 16, 85, 250])
    assert isinstance(sys, LTI)
    result = sys.damp()
    assert len(result) == 3
    for item in result:
        assert len(item) == 3  # third-order denominator: 3 poles


def test_damp_stable_real_pole():
    # 1/(s+2): pole -2; wn = |-2| = 2; zeta = 2/2 = 1
    _check(control.tf([1], [1, 2]), [-2], [2], [1])


def test_damp_underdamped_pair():
    # s^2+2s+25: poles -1 -/+ j*sqrt(25-1) = -1 -/+ j*sqrt(24)
    # wn = sqrt(1+24) = 5; zeta = 1/5 = 0.2
    _check(control.tf([1], [1, 2, 25]),
           [-1 - 1j * np.sqrt(24), -1 + 1j * np.sqrt(24)],
           [5, 5], [0.2, 0.2])


def test_damp_real_and_complex_poles_stay_paired():
    # (s+10)(s^2+6s+25) = s^3+16s^2+85s+250
    # poles -10, -3-4j, -3+4j
    # wn = 10, sqrt(9+16)=5, 5; zeta = 10/10=1, 3/5=0.6, 0.6
    _check(control.tf([1], [1, 16, 85, 250]),
           [-10, -3 - 4j, -3 + 4j],
           [10, 5, 5], [1, 0.6, 0.6])


def test_damp_state_space_diagonal():
    # eigenvalues -10, -4, -1; wn = 10, 4, 1; zeta = 1 for each
    sys = control.ss(np.diag([-1.0, -10.0, -4.0]), np.ones((3, 1)),
                     np.ones((1, 3)), 0)
    _check(sys, [-10, -4, -1], [10, 4, 1], [1, 1, 1])


def test_damp_state_space_companion():
    # det(sI-A) = s^2+6s+100; poles -3 -/+ j*sqrt(100-9) = -3 -/+ j*sqrt(91)
    # wn = sqrt(100) = 10; zeta = 3/10 = 0.3
    sys = control.ss([[0, 1], [-100, -6]], [[0], [1]], [[1, 0]], 0)
    _check(sys,
           [-3 - 1j * np.sqrt(91), -3 + 1j * np.sqrt(91)],
           [10, 10], [0.3, 0.3])


def test_damp_unstable_real_pole_has_negative_damping():
    # 1/(s-3): pole 3; wn = 3; zeta = -3/3 = -1
    _check(control.tf([1], [1, -3]), [3], [3], [-1])


def test_damp_unstable_complex_pair():
    # s^2-2s+4: poles 1 -/+ j*sqrt(3); wn = sqrt(1+3) = 2; zeta = -1/2
    _check(control.tf([1], [1, -2, 4]),
           [1 - 1j * np.sqrt(3), 1 + 1j * np.sqrt(3)],
           [2, 2], [-0.5, -0.5])


def test_damp_undamped_pair():
    # s^2+9: poles -/+ 3j; wn = 3; zeta = 0/3 = 0
    _check(control.tf([1], [1, 0, 9]), [-3j, 3j], [3, 3], [0, 0])


def test_damp_widely_separated_poles():
    # eigenvalues -1000, -0.001; wn = 1000, 0.001; zeta = 1, 1
    sys = control.ss(np.diag([-0.001, -1000.0]), [[1], [1]], [[1, 1]], 0)
    wn, zeta, poles = _damp_sorted(sys)
    np.testing.assert_allclose(poles, [-1000, -0.001], rtol=1e-8)
    np.testing.assert_allclose(wn, [1000, 0.001], rtol=1e-8)
    np.testing.assert_allclose(zeta, [1, 1], rtol=1e-8)


def test_damp_discrete_returns_system_pole_locations():
    # z^2 - z + 0.5: poles (1 -/+ sqrt(1-2))/2 = 0.5 -/+ 0.5j
    sys = control.tf([1], [1, -1, 0.5], 0.1)
    _, _, poles = _damp_sorted(sys)
    np.testing.assert_allclose(poles, [0.5 - 0.5j, 0.5 + 0.5j], rtol=1e-8)


# NOT SETTLED: The documentation gives no formula for wn and zeta in discrete time; should they use the continuous equivalent s = ln(z)/dt (wn in rad/s) or the z-plane pole directly, and what dt applies when dt=True?
