import numpy as np
import pytest

from cellsim.cell.clearance import ExposureProfile, HepaticClearance


def _clearance(CLint_L_per_h=10.0, fu_plasma=1.0, Vd_L=70.0):
    return HepaticClearance(
        CLint_L_per_h=CLint_L_per_h, fu_plasma=fu_plasma, Vd_L=Vd_L
    )


def _profile(t_h, C_M, dose_mol=1e-3, n_doses=1, interval_h=None, clearance=None):
    return ExposureProfile(
        t_h=list(t_h),
        C_M=list(C_M),
        dose_mol=dose_mol,
        n_doses=n_doses,
        interval_h=interval_h,
        clearance=clearance if clearance is not None else _clearance(),
    )


def test_auc_single_trapezoid():
    p = _profile([0.0, 1.0], [0.0, 2.0])
    # 0.5 * (0.0 + 2.0) * (1.0 - 0.0) = 1.0
    assert p.auc_M_h() == pytest.approx(1.0, rel=1e-12, abs=1e-15)


def test_auc_constant_concentration_is_rectangle():
    p = _profile([0.0, 2.0, 4.0], [3.0, 3.0, 3.0])
    # 0.5*(3+3)*2 + 0.5*(3+3)*2 = 6 + 6 = 12.0
    assert p.auc_M_h() == pytest.approx(12.0, rel=1e-12)


def test_auc_uneven_spacing():
    p = _profile([0.0, 1.0, 3.0, 6.0], [0.0, 4.0, 2.0, 0.0])
    # 0.5*(0+4)*1 = 2.0 ; 0.5*(4+2)*2 = 6.0 ; 0.5*(2+0)*3 = 3.0 -> 11.0
    assert p.auc_M_h() == pytest.approx(11.0, rel=1e-12)


def test_auc_triangle_rise_and_fall():
    p = _profile([0.0, 2.0, 4.0], [0.0, 5.0, 0.0])
    # 0.5*(0+5)*2 + 0.5*(5+0)*2 = 5 + 5 = 10.0
    assert p.auc_M_h() == pytest.approx(10.0, rel=1e-12)


def test_auc_single_sample_window_has_zero_width():
    p = _profile([3.0], [7.0])
    # no interval between samples -> 0.0
    assert p.auc_M_h() == pytest.approx(0.0, abs=1e-15)


def test_auc_matches_explicit_trapezoid_sum_on_decay_curve():
    t = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
    C = [1e-6 * np.exp(-0.3 * x) for x in t]
    p = _profile(t, C)
    # sum over i of 0.5*(C[i]+C[i+1])*(t[i+1]-t[i])
    expected = sum(
        0.5 * (C[i] + C[i + 1]) * (t[i + 1] - t[i]) for i in range(len(t) - 1)
    )
    assert p.auc_M_h() == pytest.approx(expected, rel=1e-12)


def test_auc_is_additive_over_split_window():
    t_all = [0.0, 1.0, 2.0, 4.0, 7.0]
    C_all = [0.0, 3.0, 5.0, 2.0, 1.0]
    whole = _profile(t_all, C_all).auc_M_h()
    first = _profile(t_all[:3], C_all[:3]).auc_M_h()
    second = _profile(t_all[2:], C_all[2:]).auc_M_h()
    # 0.5*(0+3)*1 + 0.5*(3+5)*1 = 1.5 + 4.0 = 5.5 (first)
    # 0.5*(5+2)*2 + 0.5*(2+1)*3 = 7.0 + 4.5 = 11.5 (second) -> 17.0 total
    assert first == pytest.approx(5.5, rel=1e-12)
    assert second == pytest.approx(11.5, rel=1e-12)
    assert whole == pytest.approx(17.0, rel=1e-12)
    assert whole == pytest.approx(first + second, rel=1e-12)


def test_auc_scales_linearly_with_concentration():
    t = [0.0, 1.0, 2.5, 4.0]
    C = [1.0, 2.0, 0.5, 0.25]
    base = _profile(t, C).auc_M_h()
    scaled = _profile(t, [3.0 * c for c in C]).auc_M_h()
    # 0.5*(1+2)*1 + 0.5*(2+0.5)*1.5 + 0.5*(0.5+0.25)*1.5 = 1.5 + 1.875 + 0.5625 = 3.9375
    assert base == pytest.approx(3.9375, rel=1e-12)
    assert scaled == pytest.approx(3.0 * 3.9375, rel=1e-12)  # 11.8125


def test_auc_depends_only_on_time_differences():
    C = [0.0, 4.0, 1.0]
    at_zero = _profile([0.0, 2.0, 3.0], C).auc_M_h()
    shifted = _profile([10.0, 12.0, 13.0], C).auc_M_h()
    # 0.5*(0+4)*2 + 0.5*(4+1)*1 = 4.0 + 2.5 = 6.5, unchanged by a time offset
    assert at_zero == pytest.approx(6.5, rel=1e-12)
    assert shifted == pytest.approx(6.5, rel=1e-12)


def test_auc_ignores_clearance_and_dose_metadata():
    t = [0.0, 1.0, 2.0]
    C = [2.0, 2.0, 2.0]
    a = _profile(t, C, dose_mol=1e-6, n_doses=1, interval_h=None,
                 clearance=_clearance(CLint_L_per_h=1.0, fu_plasma=0.05, Vd_L=10.0))
    b = _profile(t, C, dose_mol=5e-3, n_doses=4, interval_h=6.0,
                 clearance=_clearance(CLint_L_per_h=500.0, fu_plasma=1.0, Vd_L=250.0))
    # 0.5*(2+2)*1 + 0.5*(2+2)*1 = 2 + 2 = 4.0 for both
    assert a.auc_M_h() == pytest.approx(4.0, rel=1e-12)
    assert b.auc_M_h() == pytest.approx(4.0, rel=1e-12)


def test_auc_zero_concentration_curve_is_zero():
    p = _profile([0.0, 1.0, 2.0, 5.0], [0.0, 0.0, 0.0, 0.0])
    # every trapezoid has height 0 -> 0.0
    assert p.auc_M_h() == pytest.approx(0.0, abs=1e-15)


def test_auc_returns_plain_float_and_is_repeatable():
    p = _profile([0.0, 1.0, 2.0], [1.0, 3.0, 1.0])
    # 0.5*(1+3)*1 + 0.5*(3+1)*1 = 2 + 2 = 4.0
    first = p.auc_M_h()
    second = p.auc_M_h()
    assert isinstance(first, float)
    assert first == pytest.approx(4.0, rel=1e-12)
    assert second == pytest.approx(first, rel=1e-12)


def test_auc_small_realistic_molar_scale():
    t = [0.0, 1.0, 2.0, 4.0]
    C = [1e-6, 8e-7, 6e-7, 2e-7]
    p = _profile(t, C)
    # 0.5*(1e-6+8e-7)*1 = 9.0e-7
    # 0.5*(8e-7+6e-7)*1 = 7.0e-7
    # 0.5*(6e-7+2e-7)*2 = 8.0e-7
    # total = 2.4e-6 M*h
    assert p.auc_M_h() == pytest.approx(2.4e-6, rel=1e-12)

# NOT SETTLED: the method does not say whether t_h must be ascending; for a descending or unsorted t_h, should the AUC come out negative, be computed from sorted times, or be rejected?
