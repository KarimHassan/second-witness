import numpy as np
import pytest

from cellsim.cell.clearance import ExposureProfile


def make_profile(t_h, C_M, dose_mol=1e-4, n_doses=1, interval_h=None):
    # The AUC is defined by the time and concentration samples alone,
    # so no clearance model is supplied.
    return ExposureProfile(
        t_h=list(t_h),
        C_M=list(C_M),
        dose_mol=dose_mol,
        n_doses=n_doses,
        interval_h=interval_h,
        clearance=None,
    )


def approx(value):
    # abs=0 so that micromolar-scale values are not accepted by an absolute tolerance
    return pytest.approx(value, rel=1e-9, abs=0)


def test_single_interval_is_one_trapezoid():
    profile = make_profile([0.0, 2.0], [4e-6, 2e-6])
    # (4e-6 + 2e-6) / 2 * 2 h = 6e-6 M·h
    assert profile.auc_M_h() == approx(6e-6)


def test_uniform_grid_sums_trapezoids():
    profile = make_profile([0.0, 1.0, 2.0, 3.0], [0.0, 8e-6, 4e-6, 2e-6])
    # (0+8)/2*1 + (8+4)/2*1 + (4+2)/2*1 = 4 + 6 + 3 = 13e-6 M·h
    assert profile.auc_M_h() == approx(13e-6)


def test_non_uniform_grid_uses_each_interval_width():
    profile = make_profile([0.0, 0.5, 2.0, 6.0], [2e-6, 10e-6, 6e-6, 1e-6])
    # (2+10)/2*0.5 + (10+6)/2*1.5 + (6+1)/2*4 = 3 + 12 + 14 = 29e-6 M·h
    assert profile.auc_M_h() == approx(29e-6)


def test_constant_concentration_is_rectangle():
    profile = make_profile([0.0, 3.0, 7.0, 24.0], [5e-6] * 4)
    # 5e-6 M * 24 h = 1.2e-4 M·h
    assert profile.auc_M_h() == approx(1.2e-4)


def test_window_not_starting_at_zero_is_not_extended_to_zero():
    profile = make_profile([10.0, 12.0, 14.0], [3e-6, 3e-6, 3e-6])
    # window is 10 h to 14 h: 3e-6 M * 4 h = 12e-6 M·h
    assert profile.auc_M_h() == approx(12e-6)


def test_no_extrapolation_beyond_last_sample():
    profile = make_profile([0.0, 1.0], [8e-6, 4e-6])
    # (8+4)/2*1 = 6e-6 M·h; the remaining tail after 1 h is outside the window
    assert profile.auc_M_h() == approx(6e-6)


def test_coarse_exponential_decay_follows_linear_trapezoid():
    profile = make_profile([0.0, 1.0, 2.0], [16e-6, 4e-6, 1e-6])
    # linear trapezoid: (16+4)/2 + (4+1)/2 = 10 + 2.5 = 12.5e-6 M·h
    assert profile.auc_M_h() == approx(12.5e-6)


def test_fine_exponential_decay_matches_numerical_trapezoid():
    t = np.linspace(0.0, 24.0, 2401)
    c = 1e-5 * np.exp(-0.3 * t)
    profile = make_profile(t.tolist(), c.tolist())
    # sum over intervals of mean end concentration * width
    expected = float(np.sum((c[1:] + c[:-1]) / 2.0 * np.diff(t)))
    assert profile.auc_M_h() == approx(expected)


def test_repeated_dose_profile_covers_whole_window():
    profile = make_profile(
        [0.0, 12.0, 12.0, 24.0],
        [10e-6, 2e-6, 12e-6, 4e-6],
        n_doses=2,
        interval_h=12.0,
    )
    # (10+2)/2*12 + 0 (zero width at the dose jump) + (12+4)/2*12
    # = 72 + 0 + 96 = 168e-6 M·h
    assert profile.auc_M_h() == approx(168e-6)


def test_all_zero_concentration_gives_zero():
    profile = make_profile([0.0, 1.0, 2.0], [0.0, 0.0, 0.0])
    # every trapezoid has zero height
    assert profile.auc_M_h() == 0.0


def test_auc_does_not_depend_on_dose_field():
    low = make_profile([0.0, 2.0], [4e-6, 2e-6], dose_mol=1e-6)
    high = make_profile([0.0, 2.0], [4e-6, 2e-6], dose_mol=1.0)
    # both: (4+2)/2*2 = 6e-6 M·h, with no dose normalisation
    assert low.auc_M_h() == approx(6e-6)
    assert high.auc_M_h() == approx(6e-6)


def test_returns_float_and_leaves_samples_unchanged():
    profile = make_profile([0.0, 1.0, 3.0], [1e-6, 3e-6, 1e-6])
    result = profile.auc_M_h()
    # (1+3)/2*1 + (3+1)/2*2 = 2 + 4 = 6e-6 M·h
    assert isinstance(result, float)
    assert result == approx(6e-6)
    assert profile.t_h == [0.0, 1.0, 3.0]
    assert profile.C_M == [1e-6, 3e-6, 1e-6]
