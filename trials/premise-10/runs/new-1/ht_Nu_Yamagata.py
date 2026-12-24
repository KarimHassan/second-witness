import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def base_nu(Re, Pr):
    # Nu = 0.0138 * Re^0.85 * Pr^0.8 (documented equation with F = 1)
    return 0.0138 * Re**0.85 * Pr**0.8


def test_docstring_example():
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                     Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    # E = (600-650)/(700-650) = -1, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1+1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.02962
    # Nu = 283.938 * 1.02962 = 292.347
    assert Nu == pytest.approx(292.347342800, rel=1e-8)


def test_no_correction_data():
    # F = 1: 0.0138 * (1e5)^0.85 * 1.2^0.8 = 245.403 * 1.15703 = 283.938
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(base_nu(1e5, 1.2), rel=1e-9)


def test_no_correction_second_point():
    # 0.0138 * (5e4)^0.85 * 2^0.8 = 136.146 * 1.74110 = 237.044
    assert Nu_Yamagata(Re=5e4, Pr=2.0) == pytest.approx(base_nu(5e4, 2.0), rel=1e-9)


def test_temperatures_only_gives_uncorrected_value():
    # Pr_pc and heat capacities are absent, so no correction: Nu = 283.938
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, T_b=650, T_w=700, T_pc=600.0)
    assert Nu == pytest.approx(base_nu(1e5, 1.2), rel=1e-9)


def test_ratio_between_zero_and_one():
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                     Cp_b=2048.621, T_b=600, T_w=700, T_pc=650.0)
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1+1/1.5) + 1.49 = 0.206667
    # F = 0.67 * 1.5^-0.05 * (2080.845/2048.621)^0.206667 = 0.65867
    # Nu = 283.938 * 0.65867 = 187.02
    n1 = -0.77 * (1 + 1 / 1.5) + 1.49
    F = 0.67 * 1.5**-0.05 * (2080.845 / 2048.621)**n1
    assert Nu == pytest.approx(base_nu(1e5, 1.2) * F, rel=1e-9)


def test_ratio_between_zero_and_one_large_cp_ratio():
    Nu = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=4.0, Cp_avg=6000.0,
                     Cp_b=4000.0, T_b=640, T_w=680, T_pc=650.0)
    # E = 10/40 = 0.25
    # n1 = -0.77*1.25 + 1.49 = 0.5275
    # F = 0.67 * 4^-0.05 * 1.5^0.5275 = 0.77421
    # Nu = 237.044 * 0.77421 = 183.52
    F = 0.67 * 4.0**-0.05 * 1.5**0.5275
    assert Nu == pytest.approx(base_nu(5e4, 2.0) * F, rel=1e-9)


def test_negative_ratio_large_cp_ratio():
    Nu = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=4.0, Cp_avg=6000.0,
                     Cp_b=4000.0, T_b=660, T_w=700, T_pc=650.0)
    # E = -10/40 = -0.25
    # n2 = 1.44*1.25 - 0.53 = 1.27
    # F = 1.5^1.27 = 1.67354
    # Nu = 237.044 * 1.67354 = 396.70
    assert Nu == pytest.approx(base_nu(5e4, 2.0) * 1.5**1.27, rel=1e-9)


def test_ratio_above_one():
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                     Cp_b=2000.0, T_b=600, T_w=650, T_pc=700.0)
    # E = 100/50 = 2, so F = 1 and Nu = 283.938
    assert Nu == pytest.approx(base_nu(1e5, 1.2), rel=1e-9)


@pytest.mark.parametrize("T_pc, F", [
    # T_b = 600, T_w = 700, Pr_pc = 4, Cp ratio = 1.5
    # E = -0.01: F = 1.5^1.27 = 1.67354
    (599.0, 1.5**1.27),
    # E = 0.01: F = 0.67 * 4^-0.05 * 1.5^0.5275 = 0.77421
    (601.0, 0.67 * 4.0**-0.05 * 1.5**0.5275),
    # E = 0.99: same middle-range F = 0.77421
    (699.0, 0.67 * 4.0**-0.05 * 1.5**0.5275),
    # E = 1.01: F = 1
    (701.0, 1.0),
])
def test_range_selection_near_limits(T_pc, F):
    Nu = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=4.0, Cp_avg=6000.0,
                     Cp_b=4000.0, T_b=600, T_w=700, T_pc=T_pc)
    # Nu = 237.044 * F
    assert Nu == pytest.approx(base_nu(5e4, 2.0) * F, rel=1e-9)


def test_non_integer_temperatures():
    Nu = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=4.0, Cp_avg=6000.0,
                     Cp_b=4000.0, T_b=640.5, T_w=680.5, T_pc=650.5)
    # E = 10/40 = 0.25, F = 0.77421, Nu = 183.52
    F = 0.67 * 4.0**-0.05 * 1.5**0.5275
    assert Nu == pytest.approx(base_nu(5e4, 2.0) * F, rel=1e-9)


# LOOKS WRONG: the leading constant is 0.0138, but I recall Yamagata et al. (1972) giving 0.0135; the example agrees with 0.0138, so check the original paper, as these tests follow the documentation and cannot validate the constant.
# LOOKS WRONG: the Notes say [2] reported no results for this correlation, then say it was second best in [2] with a MAD of 11.5%; only one of these can be true, so check the citation.
# LOOKS WRONG: the Notes say the correlation was not tested on the database in [3], then say it was second best there; one statement or its reference number is likely wrong.
# LOOKS WRONG: T_b and T_w are annotated as int, but they are temperatures in K documented as float; float annotations would be expected.
