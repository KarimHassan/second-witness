import numpy as np
import pytest

from cellsim.cell.clearance import ExposureProfile, HepaticClearance


def make_profile(t_h, C_M, dose_mol=1e-3, n_doses=1, interval_h=None):
    return ExposureProfile(
        t_h=list(t_h),
        C_M=list(C_M),
        dose_mol=dose_mol,
        n_doses=n_doses,
        interval_h=interval_h,
        clearance=HepaticClearance(CLint_L_per_h=10.0),
    )


def approx(value):
    # abs=0 so that small molar values are still compared relatively
    return pytest.approx(value, rel=1e-9, abs=0)


def test_single_interval_is_one_trapezoid():
    profile = make_profile([0.0, 2.0], [4e-6, 2e-6])
    # (4e-6 + 2e-6) / 2 * 2 h = 6e-6 M·h
    assert profile.auc_M_h() == approx(6e-6)


def test_constant_concentration_is_rectangle():
    profile = make_profile([0.0, 1.0, 2.0, 3.0], [5e-6, 5e-6, 5e-6, 5e-6])
    # 5e-6 M * 3 h = 1.5e-5 M·h
    assert profile.auc_M_h() == approx(1.5e-5)


def test_uneven_time_steps():
    profile = make_profile([0.0, 0.5, 2.0, 6.0], [0.0, 8e-6, 4e-6, 1e-6])
    # 0.5*(0+8)/2 = 2; 1.5*(8+4)/2 = 9; 4*(4+1)/2 = 10; total 21e-6 M·h
    assert profile.auc_M_h() == approx(2.1e-5)


def test_uses_trapezoids_not_log_trapezoids_on_decay():
    profile = make_profile([0.0, 1.0, 2.0], [8e-6, 4e-6, 2e-6])
    # (8+4)/2 + (4+2)/2 = 6 + 3 = 9e-6 M·h
    assert profile.auc_M_h() == approx(9e-6)


def test_window_not_starting_at_zero():
    profile = make_profile([10.0, 12.0, 15.0], [2e-6, 6e-6, 2e-6])
    # 2*(2+6)/2 = 8; 3*(6+2)/2 = 12; total 20e-6 M·h
    assert profile.auc_M_h() == approx(2.0e-5)


def test_no_extrapolation_beyond_window():
    profile = make_profile([0.0, 1.0], [10e-6, 10e-6])
    # only the simulated 1 h counts: 10e-6 * 1 = 1e-5 M·h
    assert profile.auc_M_h() == approx(1e-5)


def test_repeated_dosing_covers_whole_window():
    profile = make_profile(
        [0.0, 11.0, 12.0, 23.0, 24.0],
        [6e-6, 2e-6, 8e-6, 4e-6, 4e-6],
        n_doses=2,
        interval_h=12.0,
    )
    # 11*(6+2)/2 = 44; 1*(2+8)/2 = 5; 11*(8+4)/2 = 66; 1*(4+4)/2 = 4
    # total 119e-6 M·h
    assert profile.auc_M_h() == approx(1.19e-4)


def test_all_zero_concentration_gives_zero():
    profile = make_profile([0.0, 1.0, 5.0], [0.0, 0.0, 0.0])
    # every trapezoid has zero height
    assert profile.auc_M_h() == 0.0


def test_very_small_concentrations_keep_precision():
    profile = make_profile([0.0, 4.0], [3e-12, 1e-12])
    # 4*(3e-12 + 1e-12)/2 = 8e-12 M·h
    assert profile.auc_M_h() == approx(8e-12)


def test_fine_grid_matches_exponential_integral():
    t = np.linspace(0.0, 10.0, 10001)
    C = 1e-5 * np.exp(-0.3 * t)
    profile = make_profile(t.tolist(), C.tolist())
    # 1e-5/0.3 * (1 - exp(-3)); trapezoid error ~ (0.3*0.001)^2/12 = 7.5e-9
    expected = 1e-5 / 0.3 * (1.0 - np.exp(-3.0))
    assert profile.auc_M_h() == pytest.approx(expected, rel=1e-7, abs=0)
