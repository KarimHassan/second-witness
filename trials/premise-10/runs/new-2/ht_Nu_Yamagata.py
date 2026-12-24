import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def check(actual, expected):
    assert actual == pytest.approx(expected, rel=1e-9)


# Uncorrected value for Re=1e5, Pr=1.2:
# 0.0138 * (1e5)^0.85 * 1.2^0.8 = 0.0138 * 17782.794 * 1.157031 = 283.938
BASE = 0.0138 * 1e5**0.85 * 1.2**0.8


def test_no_extra_information_gives_uncorrected_value():
    # F = 1, Nu = 283.938
    check(Nu_Yamagata(Re=1e5, Pr=1.2), BASE)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (5e4, 2.0), (8e5, 7.0)])
def test_uncorrected_reynolds_and_prandtl_dependence(Re, Pr):
    # Nu = 0.0138 * Re^0.85 * Pr^0.8
    check(Nu_Yamagata(Re=Re, Pr=Pr), 0.0138 * Re**0.85 * Pr**0.8)


def test_documented_example():
    # E = (600-650)/(700-650) = -1; n2 = 1.44*(1+1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.029615; Nu = 283.938*1.029615 = 292.347
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-9)


def test_negative_ratio_uses_n2():
    # E = (550-600)/(700-600) = -0.5; n2 = 1.87
    # F = 2^1.87 = 3.6553; Nu = 283.938*3.6553 = 1037.89
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=550.0)
    check(result, BASE * 2.0**1.87)


def test_intermediate_ratio_uses_n1():
    # E = (650-600)/(700-600) = 0.5; n1 = -0.77*(1+1/1.5) + 1.49 = 0.206667
    # F = 0.67 * 1.5^-0.05 * 2^0.206667 = 0.67*0.979931*1.154019 = 0.757675
    # Nu = 283.938*0.757675 = 215.13
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    n1 = -0.77 * (1 + 1 / 1.5) + 1.49
    check(result, BASE * 0.67 * 1.5**-0.05 * 2.0**n1)


def test_ratio_above_one_has_no_correction():
    # E = (750-600)/(700-600) = 1.5; F = 1; Nu = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=750.0)
    check(result, BASE)


def test_other_pseudocritical_prandtl_negative_ratio():
    # n2 = 1.44*(1+1/3) - 0.53 = 1.39
    # F = 0.5^1.39 = 0.38158; Nu = 283.938*0.38158 = 108.35
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=3.0, Cp_avg=2000.0,
                         Cp_b=4000.0, T_b=600, T_w=700, T_pc=550.0)
    check(result, BASE * 0.5**1.39)


def test_other_pseudocritical_prandtl_intermediate_ratio():
    # n1 = -0.77*(1+1/3) + 1.49 = 0.463333
    # F = 0.67 * 3^-0.05 * 0.5^0.463333 = 0.67*0.946546*0.725308 = 0.45999
    # Nu = 283.938*0.45999 = 130.61
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=3.0, Cp_avg=2000.0,
                         Cp_b=4000.0, T_b=600, T_w=700, T_pc=650.0)
    n1 = -0.77 * (1 + 1 / 3.0) + 1.49
    check(result, BASE * 0.67 * 3.0**-0.05 * 0.5**n1)


@pytest.mark.parametrize("T_pc, region", [
    (599.0, "n2"),    # E = -1/100 = -0.01
    (601.0, "n1"),    # E = 1/100 = 0.01
    (699.0, "n1"),    # E = 99/100 = 0.99
    (701.0, "one"),   # E = 101/100 = 1.01
])
def test_region_selection_near_limits(T_pc, region):
    # Pr_pc = 1.5, Cp ratio = 2
    # n2: F = 2^1.87 = 3.6553
    # n1: F = 0.67*1.5^-0.05*2^0.206667 = 0.757675
    # one: F = 1
    F = {
        "n2": 2.0**1.87,
        "n1": 0.67 * 1.5**-0.05 * 2.0**(-0.77 * (1 + 1 / 1.5) + 1.49),
        "one": 1.0,
    }[region]
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    check(result, BASE * F)


@pytest.mark.parametrize("T_pc, region", [
    (750.0, "n2"),    # E = (750-700)/(600-700) = -0.5
    (650.0, "n1"),    # E = (650-700)/(600-700) = 0.5
    (550.0, "one"),   # E = (550-700)/(600-700) = 1.5
])
def test_wall_colder_than_bulk_uses_signed_ratio(T_pc, region):
    # Same F values as above: 3.6553, 0.757675, 1
    F = {
        "n2": 2.0**1.87,
        "n1": 0.67 * 1.5**-0.05 * 2.0**(-0.77 * (1 + 1 / 1.5) + 1.49),
        "one": 1.0,
    }[region]
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=700, T_w=600, T_pc=T_pc)
    check(result, BASE * F)


def test_returns_finite_positive_scalar():
    # Nu = 0.0138 * Re^0.85 * Pr^0.8 > 0
    result = Nu_Yamagata(Re=1e5, Pr=1.2)
    assert np.isscalar(result)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: the leading constant is stated as 0.0138, but I recall Yamagata et al. (1972) giving 0.0135; these tests and the example follow 0.0138, so check it against the paper, as passing them does not validate the constant.
# LOOKS WRONG: the Notes say [2] reported no results and [3] did not test the correlation, then say it ranked second best in both (MAD 11.5% for [2]); these contradict each other, and the citations or database descriptions should be checked.
