import numpy as np
import pytest

from cellsim.cell.clearance import ExposureProfile


def make_profile(t_h, C_M, dose_mol=1e-4, n_doses=1, interval_h=None):
    # The AUC is defined by the time and concentration samples alone, so no
    # clearance model is supplied.
    return ExposureProfile(
        t_h=t_h,
        C_M=C_M,
        dose_mol=dose_mol,
        n_doses=n_doses,
        interval_h=interval_h,
        clearance=None,
    )


def approx(value):
    # abs=0 keeps the tolerance relative, which matters for molar concentrations.
    return pytest.approx(value, rel=1e-9, abs=0)


def test_single_interval_is_one_trapezoid():
    profile = make_profile([0.0, 2.0], [3.0, 1.0])
    # (3 + 1) / 2 * 2 = 4
    assert profile.auc_M_h() == approx(4.0)


def test_constant_concentration_is_a_rectangle():
    profile = make_profile([0.0, 1.0, 2.0, 3.0, 4.0], [2.5] * 5)
    # 2.5 * (4 - 0) = 10
    assert profile.auc_M_h() == approx(10.0)


def test_uneven_time_steps():
    profile = make_profile([0.0, 0.5, 2.0, 6.0], [0.0, 4.0, 2.0, 1.0])
    # (0+4)/2*0.5 + (4+2)/2*1.5 + (2+1)/2*4 = 1 + 4.5 + 6 = 11.5
    assert profile.auc_M_h() == approx(11.5)


def test_uses_trapezoids_not_a_log_or_higher_order_rule():
    profile = make_profile([0.0, 1.0, 2.0], [4.0, 1.0, 0.0])
    # (4+1)/2*1 + (1+0)/2*1 = 2.5 + 0.5 = 3.0
    # (Simpson's rule would give (4 + 4*1 + 0)/3 = 2.667)
    assert profile.auc_M_h() == approx(3.0)


def test_micromolar_values_stay_in_molar_hours():
    profile = make_profile([0.0, 1.0, 3.0], [2e-6, 6e-6, 2e-6])
    # (2e-6+6e-6)/2*1 + (6e-6+2e-6)/2*2 = 4e-6 + 8e-6 = 1.2e-5
    assert profile.auc_M_h() == approx(1.2e-5)


def test_window_starting_after_zero_is_not_extrapolated():
    profile = make_profile([5.0, 7.0, 10.0], [1.0, 3.0, 5.0])
    # (1+3)/2*2 + (3+5)/2*3 = 4 + 12 = 16
    assert profile.auc_M_h() == approx(16.0)


def test_multiple_doses_cover_the_whole_window():
    profile = make_profile(
        [0.0, 12.0, 12.5, 24.0],
        [8.0, 2.0, 10.0, 4.0],
        n_doses=2,
        interval_h=12.0,
    )
    # (8+2)/2*12 + (2+10)/2*0.5 + (10+4)/2*11.5 = 60 + 3 + 80.5 = 143.5
    assert profile.auc_M_h() == approx(143.5)


def test_dose_does_not_rescale_the_result():
    low = make_profile([0.0, 4.0], [3.0, 1.0], dose_mol=1e-6)
    high = make_profile([0.0, 4.0], [3.0, 1.0], dose_mol=1e-2)
    # (3+1)/2*4 = 8 for both, since the concentrations are identical
    assert low.auc_M_h() == approx(8.0)
    assert high.auc_M_h() == approx(8.0)


def test_all_zero_concentration_gives_zero():
    profile = make_profile([0.0, 1.0, 2.0], [0.0, 0.0, 0.0])
    # 0 * 2 = 0
    assert profile.auc_M_h() == 0.0


def test_fine_grid_exponential_decay():
    t = np.linspace(0.0, 10.0, 101)
    c = 5.0 * np.exp(-0.3 * t)
    profile = make_profile(t.tolist(), c.tolist())
    # Trapezoid sum of a geometric series with step h = 0.1, r = exp(-0.3*h):
    # h * 5 * (1 - r**100) / (1 - r) - h/2 * 5 * (1 - r**100)
    # = h/2 * 5 * (1 - exp(-3)) * (1 + r) / (1 - r)
    r = np.exp(-0.03)
    expected = 0.05 * 5.0 * (1.0 - np.exp(-3.0)) * (1.0 + r) / (1.0 - r)
    assert profile.auc_M_h() == approx(expected)
