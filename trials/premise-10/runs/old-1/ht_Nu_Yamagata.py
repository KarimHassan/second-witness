import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def test_docstring_example():
    # E = (600 - 650)/(700 - 650) = -1 < 0, so F = (Cp_avg/Cp_b)**n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-8)


def test_no_optional_arguments_gives_uncorrected_value():
    # F = 1: Nu = 0.0138 * 1e5**0.85 * 1.2**0.8
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (5e4, 3.0), (8e5, 7.5)])
def test_base_equation_over_several_inputs(Re, Pr):
    # F = 1: Nu = 0.0138 * Re**0.85 * Pr**0.8
    expected = 0.0138 * Re**0.85 * Pr**0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc, n2", [
    (1.5, 1.87),  # 1.44*(1 + 1/1.5) - 0.53 = 2.40 - 0.53
    (4.0, 1.27),  # 1.44*(1 + 1/4) - 0.53 = 1.80 - 0.53
    (8.0, 1.09),  # 1.44*(1 + 1/8) - 0.53 = 1.62 - 0.53
])
def test_negative_E_uses_n2(Pr_pc, n2):
    # E = (600 - 650)/(700 - 650) = -1
    # Nu = 0.0138 * 1e5**0.85 * 1.2**0.8 * (3000/2000)**n2
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 1.5**n2
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=Pr_pc, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc, n1", [
    (1.5, 0.62 / 3),  # -0.77*(5/3) + 1.49 = (-3.85 + 4.47)/3
    (4.0, 0.5275),    # -0.77*1.25 + 1.49 = -0.9625 + 1.49
    (8.0, 0.62375),   # -0.77*1.125 + 1.49 = -0.86625 + 1.49
])
def test_E_between_zero_and_one_uses_n1(Pr_pc, n1):
    # E = (650 - 600)/(700 - 600) = 0.5
    # F = 0.67 * Pr_pc**-0.05 * (5000/2000)**n1
    expected = (0.0138 * 1e5**0.85 * 1.2**0.8
                * 0.67 * Pr_pc**-0.05 * 2.5**n1)
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=Pr_pc, Cp_avg=5000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("T_w", [610, 620, 640])
def test_E_above_one_has_no_correction(T_w):
    # E = (650 - 600)/(T_w - 600) = 5, 2.5, 1.25, all > 1, so F = 1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=5000.0,
                         Cp_b=2000.0, T_b=600, T_w=T_w, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_unit_cp_ratio_with_negative_E_gives_uncorrected_value():
    # E = -1, F = 1**n2 = 1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2000.0,
                         Cp_b=2000.0, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_unit_cp_ratio_with_intermediate_E_keeps_prefactor():
    # E = 0.5, F = 0.67 * 1.5**-0.05 * 1**n1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 0.67 * 1.5**-0.05
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_result_is_finite_and_positive():
    result = Nu_Yamagata(Re=2e5, Pr=2.0, Pr_pc=6.0, Cp_avg=8000.0,
                         Cp_b=6000.0, T_b=640, T_w=680, T_pc=658.0)
    assert np.isfinite(result)
    assert result > 0

# LOOKS WRONG: the leading constant is stated as 0.0138, but I would expect 0.0135, which is my recollection of Yamagata et al. (1972); the docstring example and these tests follow 0.0138, so passing does not confirm it against the paper.
# LOOKS WRONG: the Notes say [3] did not test the correlation and [2] reported no results, then say it ranked second best in both (with a MAD of 11.5% for [2]); these statements conflict, so the citations should be checked.
# LOOKS WRONG: the signature types T_b and T_w as int, but I would expect float, as the Parameters section states, because temperatures in kelvin are continuous.
