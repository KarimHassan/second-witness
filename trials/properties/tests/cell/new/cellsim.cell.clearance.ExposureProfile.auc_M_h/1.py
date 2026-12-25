import numpy as np
import pytest

from cellsim.cell.clearance import ExposureProfile


def make(t, C, dose_mol=1e-3, n_doses=1, interval_h=None):
    # The AUC is defined by the simulated (t, C) window alone, so no clearance model is supplied.
    return ExposureProfile(
        t_h=list(t),
        C_M=list(C),
        dose_mol=dose_mol,
        n_doses=n_doses,
        interval_h=interval_h,
        clearance=None,
    )


def approx(value):
    # abs=0 keeps the comparison meaningful for micromolar-scale values.
    return pytest.approx(value, rel=1e-9, abs=0.0)


def test_single_trapezoid():
    # (2 - 0) * (4 + 2) / 2 = 6
    assert make([0.0, 2.0], [4.0, 2.0]).auc_M_h() == approx(6.0)


def test_constant_concentration_is_rectangle():
    # 3e-6 M * 10 h = 3e-5 M·h
    assert make([0.0, 2.5, 5.0, 10.0], [3e-6] * 4).auc_M_h() == approx(3e-5)


def test_linear_rise_is_triangle():
    # 0.5 * 4 h * 8e-6 M = 1.6e-5 M·h
    t = [0.0, 1.0, 2.0, 3.0, 4.0]
    C = [0.0, 2e-6, 4e-6, 6e-6, 8e-6]
    assert make(t, C).auc_M_h() == approx(1.6e-5)


def test_non_uniform_time_steps():
    # 0.5*(0+10)/2 = 2.5; 1.5*(10+6)/2 = 12; 4*(6+2)/2 = 16; total 30.5
    assert make([0.0, 0.5, 2.0, 6.0], [0.0, 10.0, 6.0, 2.0]).auc_M_h() == approx(30.5)


def test_curved_profile_uses_trapezoid_rule():
    # C = t^2: (0+1)/2 + (1+4)/2 + (4+9)/2 = 0.5 + 2.5 + 6.5 = 9.5
    # (Simpson's rule or the exact integral would give 9)
    assert make([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 4.0, 9.0]).auc_M_h() == approx(9.5)


def test_exponential_decay_uses_linear_trapezoid():
    # (8+4)/2 + (4+2)/2 + (2+1)/2 = 6 + 3 + 1.5 = 10.5
    # (a log-trapezoid would give 7/ln 2 = 10.099)
    assert make([0.0, 1.0, 2.0, 3.0], [8.0, 4.0, 2.0, 1.0]).auc_M_h() == approx(10.5)


def test_no_extrapolation_beyond_window():
    # (1 - 0) * (10 + 5) / 2 = 7.5; no terminal tail is added
    assert make([0.0, 1.0], [10.0, 5.0]).auc_M_h() == approx(7.5)


def test_window_not_starting_at_zero():
    # (7 - 5) * (3 + 1) / 2 = 4; nothing is added for 0 to 5 h
    assert make([5.0, 7.0], [3.0, 1.0]).auc_M_h() == approx(4.0)


def test_multiple_dose_profile_covers_all_doses():
    # trapezoids of width 1: (5+1)/2 = 3; (1+6)/2 = 3.5; (6+2)/2 = 4; total 10.5
    profile = make([0.0, 1.0, 2.0, 3.0], [5.0, 1.0, 6.0, 2.0], n_doses=2, interval_h=2.0)
    assert profile.auc_M_h() == approx(10.5)


def test_zero_concentration_throughout():
    # 0 * 24 h = 0
    assert make([0.0, 12.0, 24.0], [0.0, 0.0, 0.0]).auc_M_h() == 0.0


def test_dense_grid_converges_to_analytic_integral():
    # integral of 2e-6*exp(-0.3 t) over 0..24 = 2e-6/0.3 * (1 - exp(-7.2))
    # trapezoid relative error is about (0.3*0.001)^2/12 = 7.5e-9
    t = np.linspace(0.0, 24.0, 24001)
    C = 2e-6 * np.exp(-0.3 * t)
    expected = 2e-6 / 0.3 * (1.0 - np.exp(-7.2))
    assert make(t, C).auc_M_h() == pytest.approx(expected, rel=1e-6, abs=0.0)


def test_scales_linearly_with_concentration():
    # base: (1+3)/2 + 2*(3+2)/2 = 2 + 5 = 7; tripled concentrations give 21
    t = [0.0, 1.0, 3.0]
    assert make(t, [1.0, 3.0, 2.0]).auc_M_h() == approx(7.0)
    assert make(t, [3.0, 9.0, 6.0]).auc_M_h() == approx(21.0)


def test_repeated_call_is_stable_and_does_not_mutate():
    # (2 - 0) * (4 + 2) / 2 = 6
    profile = make([0.0, 2.0], [4.0, 2.0])
    assert profile.auc_M_h() == approx(6.0)
    assert profile.auc_M_h() == approx(6.0)
    assert profile.t_h == [0.0, 2.0]
    assert profile.C_M == [4.0, 2.0]
