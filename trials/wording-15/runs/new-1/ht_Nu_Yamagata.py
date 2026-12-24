import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata

REL = 1e-9


def base(Re, Pr):
    # Nu_b without correction: 0.0138 * Re^0.85 * Pr^0.8
    return 0.0138 * Re**0.85 * Pr**0.8


def test_documented_example():
    # E = (600-650)/(700-650) = -1, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.029616
    # Nu = 0.0138 * 17782.794 * 1.157031 * 1.029616 = 292.347
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=REL)


def test_no_optional_information():
    # F = 1: Nu = 0.0138 * (1e5)^0.85 * 1.2^0.8
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(
        0.0138 * 1e5**0.85 * 1.2**0.8, rel=REL)


@pytest.mark.parametrize("Re, Pr", [(2e4, 0.9), (5e5, 3.0), (1e6, 7.5)])
def test_uncorrected_other_inputs(Re, Pr):
    # F = 1: Nu = 0.0138 * Re^0.85 * Pr^0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(base(Re, Pr), rel=REL)


def test_middle_branch():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1 + 1/2) + 1.49 = 0.335
    # F = 0.67 * 2^-0.05 * (5000/4000)^0.335
    expected = base(1e5, 1.2) * 0.67 * 2.0**-0.05 * 1.25**0.335
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=5000.0,
                         Cp_b=4000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=REL)


def test_middle_branch_cp_ratio_below_one():
    # E = 0.5; n1 = -0.77*(1 + 1/4) + 1.49 = 0.5275
    # F = 0.67 * 4^-0.05 * (3000/6000)^0.5275
    expected = base(2e5, 1.5) * 0.67 * 4.0**-0.05 * 0.5**0.5275
    result = Nu_Yamagata(Re=2e5, Pr=1.5, Pr_pc=4.0, Cp_avg=3000.0,
                         Cp_b=6000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=REL)


def test_middle_branch_equal_heat_capacities():
    # E = 0.5; Cp ratio = 1, so F = 0.67 * 2^-0.05
    expected = base(1e5, 1.2) * 0.67 * 2.0**-0.05
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=4000.0,
                         Cp_b=4000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("T_pc", [601.0, 699.0])
def test_middle_branch_near_limits(T_pc):
    # E = 0.01 or 0.99; n1 = 0.335
    # F = 0.67 * 2^-0.05 * 1.25^0.335
    expected = base(1e5, 1.2) * 0.67 * 2.0**-0.05 * 1.25**0.335
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=5000.0,
                         Cp_b=4000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("T_pc", [599.0, 550.0])
def test_negative_ratio_branch(T_pc):
    # E = -0.01 or -0.5
    # n2 = 1.44*(1 + 1/2) - 0.53 = 1.63
    # F = (5000/4000)^1.63
    expected = base(1e5, 1.2) * 1.25**1.63
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=5000.0,
                         Cp_b=4000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("T_pc", [701.0, 800.0])
def test_ratio_above_one_has_no_correction(T_pc):
    # E = 1.01 or 2, so F = 1
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=5000.0,
                         Cp_b=4000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(base(1e5, 1.2), rel=REL)


# WORDING: the Notes say [2] and [3] considered the correlation without testing it or reporting results, yet also rank it second best in them; correct the statements or their reference numbers.
# WORDING: "decrees Celsius" should be "degrees Celsius", and the signature's `int` hint for T_b and T_w should be `float`, as documented.
