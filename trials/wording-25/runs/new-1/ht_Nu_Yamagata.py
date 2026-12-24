import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata

RE = 1e5
PR = 1.2
PR_PC = 1.5
CP_B = 2000.0
CP_AVG = 3000.0  # Cp_avg/Cp_b = 1.5

# 0.0138 * (1e5)^0.85 * 1.2^0.8 = 0.0138 * 17782.79 * 1.15703 ~= 283.94
BASE = 0.0138 * RE**0.85 * PR**0.8

# n1 = -0.77*(1 + 1/1.5) + 1.49 = -1.283333 + 1.49 = 0.206667
N1 = -0.77 * (1.0 + 1.0 / PR_PC) + 1.49

# n2 = 1.44*(1 + 1/1.5) - 0.53 = 2.4 - 0.53 = 1.87
N2 = 1.44 * (1.0 + 1.0 / PR_PC) - 0.53


def call(T_b, T_w, T_pc, Cp_avg=CP_AVG, Pr_pc=PR_PC):
    return Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=Pr_pc, Cp_avg=Cp_avg, Cp_b=CP_B,
                       T_b=T_b, T_w=T_w, T_pc=T_pc)


def test_without_correction_data():
    # F = 1, so Nu ~= 283.94
    assert Nu_Yamagata(Re=RE, Pr=PR) == pytest.approx(BASE, rel=1e-9)


def test_documented_example():
    # E = (600-650)/(700-650) = -1, so F = (2080.845/2048.621)^1.87 ~= 1.02962
    # Nu = 283.94 * 1.02962 ~= 292.347
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-8)


def test_pseudocritical_below_bulk_temperature():
    # E = (600-650)/(700-650) = -1; F = 1.5^1.87 ~= 2.1345
    # Nu = 283.94 * 2.1345 ~= 606.06
    expected = BASE * 1.5**N2
    assert call(650.0, 700.0, 600.0) == pytest.approx(expected, rel=1e-9)


def test_pseudocritical_between_bulk_and_wall():
    # E = (650-600)/(700-600) = 0.5
    # F = 0.67 * 1.5^-0.05 * 1.5^0.206667 ~= 0.71394
    # Nu = 283.94 * 0.71394 ~= 202.72
    expected = BASE * 0.67 * PR_PC**-0.05 * 1.5**N1
    assert call(600.0, 700.0, 650.0) == pytest.approx(expected, rel=1e-9)


def test_pseudocritical_above_wall_temperature():
    # E = (650-600)/(620-600) = 2.5; F = 1; Nu ~= 283.94
    assert call(600.0, 620.0, 650.0) == pytest.approx(BASE, rel=1e-9)


@pytest.mark.parametrize("Pr_pc", [0.9, 3.0, 8.0])
def test_exponent_n1_depends_on_pr_pc(Pr_pc):
    # E = 0.5; n1 = -0.77*(1 + 1/Pr_pc) + 1.49
    # F = 0.67 * Pr_pc^-0.05 * 1.5^n1
    n1 = -0.77 * (1.0 + 1.0 / Pr_pc) + 1.49
    expected = BASE * 0.67 * Pr_pc**-0.05 * 1.5**n1
    result = call(600.0, 700.0, 650.0, Pr_pc=Pr_pc)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Pr_pc", [0.9, 3.0, 8.0])
def test_exponent_n2_depends_on_pr_pc(Pr_pc):
    # E = -1; n2 = 1.44*(1 + 1/Pr_pc) - 0.53; F = 1.5^n2
    n2 = 1.44 * (1.0 + 1.0 / Pr_pc) - 0.53
    expected = BASE * 1.5**n2
    result = call(650.0, 700.0, 600.0, Pr_pc=Pr_pc)
    assert result == pytest.approx(expected, rel=1e-9)


def test_reynolds_number_exponent():
    # Doubling Re multiplies Nu by 2^0.85 ~= 1.8025
    ratio = Nu_Yamagata(Re=2e5, Pr=PR) / Nu_Yamagata(Re=1e5, Pr=PR)
    assert ratio == pytest.approx(2.0**0.85, rel=1e-9)


def test_prandtl_number_exponent():
    # Doubling Pr multiplies Nu by 2^0.8 ~= 1.7411
    ratio = Nu_Yamagata(Re=RE, Pr=2.4) / Nu_Yamagata(Re=RE, Pr=1.2)
    assert ratio == pytest.approx(2.0**0.8, rel=1e-9)


# LOOKS WRONG: the leading constant is stated as 0.0138, I would expect 0.0135, because that is my recollection of Yamagata et al. (1972) as quoted in reviews (check the paper); the example output and these tests follow 0.0138.
# LOOKS WRONG: the Notes say the correlation was "considered but not tested" in [3] and also "was the second best" in [3], I would expect one of these to cite a different source, because they contradict each other.

# WORDING: "decrees Celsius", should be "degrees Celsius".
# WORDING: T_b and T_w are typed as int in the signature, should be float.
