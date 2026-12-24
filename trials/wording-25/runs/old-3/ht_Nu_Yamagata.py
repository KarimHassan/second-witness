import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def base(Re, Pr):
    # Nu_b = 0.0138 Re^0.85 Pr^0.8, with F = 1
    return 0.0138 * Re**0.85 * Pr**0.8


def test_documented_example():
    # E = (600-650)/(700-650) = -1, so the n2 branch applies
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # Nu = 283.938 * (2080.845/2048.621)^1.87 = 292.347342800
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-9)


def test_no_optional_arguments_gives_uncorrected_value():
    # 0.0138 * (1e5)^0.85 * 1.2^0.8 = 0.0138 * 17782.794 * 1.157031 = 283.938
    expected = base(1e5, 1.2)
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (5e4, 2.0), (8e5, 7.5)])
def test_uncorrected_value_over_several_inputs(Re, Pr):
    # 0.0138 * Re^0.85 * Pr^0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(base(Re, Pr), rel=1e-9)


def test_negative_ratio_uses_n2():
    # E = (600-650)/(700-650) = -1 < 0
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (3000/2000)^1.87 = 2.13447
    # Nu = 283.938 * 2.13447 = about 606.06
    expected = base(1e5, 1.2) * 1.5**1.87
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_intermediate_ratio_uses_n1():
    # E = (625-600)/(700-600) = 0.25
    # n1 = -0.77*(1 + 1/1.5) + 1.49 = 0.2066667
    # F = 0.67 * 1.5^-0.05 * (3000/2000)^0.2066667 = 0.71394
    # Nu = 283.938 * 0.71394 = about 202.72
    n1 = -0.77 * (1 + 1 / 1.5) + 1.49
    expected = base(1e5, 1.2) * 0.67 * 1.5**-0.05 * 1.5**n1
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=625.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_ratio_above_one_has_no_correction():
    # E = (700-600)/(650-600) = 2 > 1, so F = 1 and Nu = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=650, T_pc=700.0)
    assert result == pytest.approx(base(1e5, 1.2), rel=1e-9)


def test_n2_depends_on_pseudocritical_prandtl():
    # E = (600-650)/(700-650) = -1
    # n2 = 1.44*(1 + 1/4) - 0.53 = 1.27
    # F = (5000/2500)^1.27 = 2^1.27
    expected = base(2e5, 1.5) * 2.0**1.27
    result = Nu_Yamagata(Re=2e5, Pr=1.5, Pr_pc=4.0, Cp_avg=5000.0,
                         Cp_b=2500.0, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_n1_depends_on_pseudocritical_prandtl():
    # E = (660-600)/(700-600) = 0.6
    # n1 = -0.77*(1 + 1/4) + 1.49 = 0.5275
    # F = 0.67 * 4^-0.05 * (5000/2500)^0.5275
    expected = base(2e5, 1.5) * 0.67 * 4.0**-0.05 * 2.0**0.5275
    result = Nu_Yamagata(Re=2e5, Pr=1.5, Pr_pc=4.0, Cp_avg=5000.0,
                         Cp_b=2500.0, T_b=600, T_w=700, T_pc=660.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_intermediate_branch_with_equal_heat_capacities():
    # E = (625-600)/(700-600) = 0.25
    # Cp ratio = 1, so F = 0.67 * 2^-0.05 = 0.64718
    expected = base(1e5, 1.2) * 0.67 * 2.0**-0.05
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=2000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=625.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_result_is_finite_and_positive():
    # Every factor in 0.0138 Re^0.85 Pr^0.8 F is positive and finite
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=625.0)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: the leading constant is stated as 0.0138, but I would expect 0.0135, as I recall Yamagata et al. (1972) giving Nu = 0.0135 Re^0.85 Pr^0.8 Fc; these tests and the example follow 0.0138, so check it against the paper.
# LOOKS WRONG: the Notes say [2] reported no results for this correlation and also that it was second best in [2] with a MAD of 11.5%; these contradict each other, so one statement or citation is likely misattributed.
# LOOKS WRONG: the Notes say [3] considered but did not test this correlation and also that it was second best in [3]; these cannot both be true, so the source should be checked.
