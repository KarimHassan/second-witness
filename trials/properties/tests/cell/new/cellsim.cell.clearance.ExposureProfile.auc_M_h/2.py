import numpy as np
import pytest

from cellsim.cell.clearance import ExposureProfile


def make_profile(t_h, C_M, dose_mol=1e-4, n_doses=1, interval_h=None):
    # The AUC is defined by the concentration-time samples alone,
    # so no clearance model is supplied.
    return ExposureProfile(
        t_h=list(t_h),
        C_M=list(C_M),
        dose_mol=dose_mol,
        n_doses=n_doses,
        interval_h=interval_h,
        clearance=None,
    )


def test_single_interval_is_one_trapezoid():
    p = make_profile([0.0, 2.0], [3e-6, 1e-6])
    # 2 h * (3e-6 + 1e-6) / 2 = 4e-6 M·h
    assert p.auc_M_h() == pytest.approx(4e-6, rel=1e-9, abs=0)


def test_constant_concentration_is_rectangle():
    p = make_profile([0.0, 1.0, 2.0, 3.0, 4.0], [5e-6] * 5)
    # 5e-6 M * 4 h = 2e-5 M·h
    assert p.auc_M_h() == pytest.approx(2e-5, rel=1e-9, abs=0)


def test_nonuniform_time_steps():
    p = make_profile([0.0, 0.5, 2.0, 6.0], [0.0, 8e-6, 4e-6, 1e-6])
    # 0.5*(0+8e-6)/2   = 2e-6
    # 1.5*(8e-6+4e-6)/2 = 9e-6
    # 4.0*(4e-6+1e-6)/2 = 10e-6
    # total = 21e-6 M·h
    assert p.auc_M_h() == pytest.approx(21e-6, rel=1e-9, abs=0)


def test_window_not_starting_at_zero():
    p = make_profile([10.0, 11.0, 13.0], [2e-6, 6e-6, 2e-6])
    # 1*(2e-6+6e-6)/2 = 4e-6; 2*(6e-6+2e-6)/2 = 8e-6; total = 12e-6 M·h
    assert p.auc_M_h() == pytest.approx(12e-6, rel=1e-9, abs=0)


def test_no_extrapolation_beyond_simulated_window():
    p = make_profile([0.0, 1.0, 2.0], [8e-6, 4e-6, 2e-6])
    # (8e-6+4e-6)/2 + (4e-6+2e-6)/2 = 6e-6 + 3e-6 = 9e-6 M·h (no terminal tail)
    assert p.auc_M_h() == pytest.approx(9e-6, rel=1e-9, abs=0)


def test_multiple_dose_profile_covers_whole_window():
    p = make_profile(
        [0.0, 6.0, 12.0, 18.0, 24.0],
        [4e-6, 1e-6, 5e-6, 2e-6, 1e-6],
        n_doses=2,
        interval_h=12.0,
    )
    # 6*(4+1)/2 = 15; 6*(1+5)/2 = 18; 6*(5+2)/2 = 21; 6*(2+1)/2 = 9
    # total = 63e-6 M·h over all doses
    assert p.auc_M_h() == pytest.approx(63e-6, rel=1e-9, abs=0)


def test_exponential_decay_uses_linear_trapezoid():
    t = np.arange(0.0, 5.0, 1.0)
    C = 1.6e-5 * 0.5 ** t  # 16, 8, 4, 2, 1 (e-6 M)
    p = make_profile(t.tolist(), C.tolist())
    # 12e-6 + 6e-6 + 3e-6 + 1.5e-6 = 22.5e-6 M·h
    assert p.auc_M_h() == pytest.approx(22.5e-6, rel=1e-9, abs=0)


def test_zero_concentration_gives_zero_area():
    p = make_profile([0.0, 1.0, 5.0], [0.0, 0.0, 0.0])
    # every trapezoid has zero height, so the area is 0
    assert p.auc_M_h() == pytest.approx(0.0, abs=1e-18)


def test_scales_linearly_with_concentration():
    t = [0.0, 1.0, 3.0]
    base = make_profile(t, [1e-6, 3e-6, 1e-6])
    triple = make_profile(t, [3e-6, 9e-6, 3e-6])
    # base: 1*(1+3)/2 + 2*(3+1)/2 = 6e-6; triple: 3 * 6e-6 = 18e-6
    assert base.auc_M_h() == pytest.approx(6e-6, rel=1e-9, abs=0)
    assert triple.auc_M_h() == pytest.approx(18e-6, rel=1e-9, abs=0)
