import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams, critical_occupancy

# The documentation does not give the field names for c and tau, so they are
# left at their defaults and recovered from the function's own output.
#   E* = g / (k_prolif*c + k_maxkill),  g = k_prolif - k_death_basal
#   theta* = E* / (tau*(1 - E*))
# so   1/theta* = tau*(1/E* - 1) = tau*(k_prolif*c + k_maxkill - g) / g
# This is linear in k_maxkill with slope tau/g.
# A large k_maxkill keeps E* and theta* small, well inside the reachable range.


def _theta(kp, kd, km):
    return critical_occupancy(
        CellFateParams(k_prolif=kp, k_death_basal=kd, k_maxkill=km)
    )


def _recover_tau_c(kp, kd):
    g = kp - kd
    y1 = 1.0 / _theta(kp, kd, 100.0)
    y2 = 1.0 / _theta(kp, kd, 200.0)
    tau = g * (y2 - y1) / (200.0 - 100.0)  # slope = tau/g
    # y1 = tau*(kp*c + 100 - g)/g  =>  c = (y1*g/tau - 100 + g)/kp
    c = (y1 * g / tau - 100.0 + g) / kp
    return tau, c


def test_default_argument_matches_default_params():
    implicit = critical_occupancy()
    explicit = critical_occupancy(CellFateParams())
    if explicit is None:
        assert implicit is None
    else:
        assert implicit == pytest.approx(explicit)


def test_growing_cells_with_strong_kill_give_finite_positive_occupancy():
    # g = 1.0 - 0.2 = 0.8 > 0 and E* <= 0.8/100 = 0.008 < 1
    theta = _theta(1.0, 0.2, 100.0)
    assert theta is not None
    assert np.isfinite(theta)
    assert theta > 0.0


def test_reciprocal_occupancy_is_linear_in_maxkill():
    # 1/theta* = tau*(kp*c + km - g)/g, so equal steps in km give equal steps
    y = [1.0 / _theta(1.0, 0.2, km) for km in (100.0, 200.0, 300.0)]
    assert y[2] - y[1] == pytest.approx(y[1] - y[0], rel=1e-8)


def test_recovered_tau_and_c_do_not_depend_on_rates():
    # tau and c are held fixed, so every choice of rates must recover the same pair
    tau_a, c_a = _recover_tau_c(1.0, 0.2)
    tau_b, c_b = _recover_tau_c(2.0, 0.5)
    tau_c, c_c = _recover_tau_c(0.7, 0.0)
    assert tau_a > 0.0
    assert [tau_b, tau_c] == pytest.approx([tau_a, tau_a], rel=1e-7)
    assert [c_b, c_c] == pytest.approx([c_a, c_a], rel=1e-7, abs=1e-8)


def test_closed_form_at_held_out_point():
    tau, c = _recover_tau_c(1.0, 0.2)
    kp, kd, km = 1.5, 0.3, 80.0
    # E* = (1.5 - 0.3)/(1.5*c + 80)
    e_star = (kp - kd) / (kp * c + km)
    # theta* = E*/(tau*(1 - E*))
    expected = e_star / (tau * (1.0 - e_star))
    assert _theta(kp, kd, km) == pytest.approx(expected, rel=1e-7)


def test_time_unit_rescaling_leaves_occupancy_unchanged():
    # E* is a ratio of rates: multiplying all three by 24 cancels
    assert _theta(24.0, 4.8, 2400.0) == pytest.approx(_theta(1.0, 0.2, 100.0))


def test_occupancy_falls_as_maxkill_grows():
    # E* = g/(kp*c + km) falls with km, and theta* rises with E*
    assert _theta(1.0, 0.2, 100.0) > _theta(1.0, 0.2, 200.0)


def test_occupancy_rises_as_proliferation_grows():
    # dE*/dkp has the sign of km + c*kd, which is positive
    assert _theta(2.0, 0.2, 100.0) > _theta(1.0, 0.2, 100.0)


def test_occupancy_falls_as_basal_death_grows():
    # a larger kd shrinks g, so less drug effect is needed
    assert _theta(1.0, 0.5, 100.0) < _theta(1.0, 0.2, 100.0)


def test_shrinking_cells_return_none():
    # g = 0.2 - 0.5 = -0.3 < 0: not growing
    assert _theta(0.2, 0.5, 100.0) is None


def test_unstoppable_cells_return_none():
    _, c = _recover_tau_c(1.0, 0.2)
    # kp = 1, kd = 0, so E* = 1/(c + km). For E* = 1.25, km = 0.8 - c
    km = 0.8 - c
    if km < 0.0:
        pytest.skip("default c is too large to reach E* = 1.25 with km >= 0")
    assert _theta(1.0, 0.0, km) is None


# LOOKS WRONG: None is returned only if E* >= 1, described as "can never stop these cells, at any occupancy"; I would expect None whenever E* > tau/(1+tau), because occupancy cannot exceed 1 and otherwise theta* = E*/(tau*(1-E*)) comes out above 1.
