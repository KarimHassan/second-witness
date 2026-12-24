import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def base(Re, Pr):
    # Nu_b without correction: 0.0138 * Re^0.85 * Pr^0.8
    return 0.0138 * Re**0.85 * Pr**0.8


def test_no_optional_data_gives_uncorrected_value():
    # 0.0138 * 1e5^0.85 (17782.794) * 1.2^0.8 (1.157030) = 283.938
    expected = base(1e5, 1.2)
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=1e-9)


def test_documented_example():
    # E = (600-650)/(700-650) = -1, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.029615
    # Nu = 283.938 * 1.029615 = 292.347
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-8)


def test_negative_E_uses_n2():
    # E = (550-600)/(700-600) = -0.5
    # n2 = 1.44*(5/3) - 0.53 = 1.87
    # F = 1.5^1.87 = 2.134475; Nu = 283.938 * F = 606.06
    expected = base(1e5, 1.2) * (3000.0/2000.0)**(1.44*(1 + 1/1.5) - 0.53)
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=550.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_intermediate_E_uses_n1_and_prefactor():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(5/3) + 1.49 = 0.206667
    # F = 0.67 * 1.5^-0.05 * 1.5^0.206667 = 0.656554 * 1.087406 = 0.713940
    # Nu = 283.938 * F = 202.71
    F = 0.67 * 1.5**-0.05 * 1.5**(-0.77*(1 + 1/1.5) + 1.49)
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(base(1e5, 1.2) * F, rel=1e-9)


def test_E_above_one_has_no_correction():
    # E = (750-600)/(700-600) = 1.5, so F = 1; Nu = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=750.0)
    assert result == pytest.approx(base(1e5, 1.2), rel=1e-9)


def test_negative_E_second_state():
    # E = (550-600)/(700-600) = -0.5
    # n2 = 1.44*(4/3) - 0.53 = 1.39
    # Nu = 237.04 * 0.8^1.39 (0.733322) = 173.83
    expected = base(5e4, 2.0) * 0.8**(1.44*(1 + 1/3.0) - 0.53)
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=3.0, Cp_avg=4000.0,
                         Cp_b=5000.0, T_b=600, T_w=700, T_pc=550.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_intermediate_E_second_state():
    # E = 0.5; n1 = -0.77*(4/3) + 1.49 = 0.463333
    # F = 0.67 * 3^-0.05 * 0.8^0.463333 = 0.634188 * 0.901776 = 0.571896
    # Nu = 237.04 * F = 135.56
    F = 0.67 * 3.0**-0.05 * 0.8**(-0.77*(1 + 1/3.0) + 1.49)
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=3.0, Cp_avg=4000.0,
                         Cp_b=5000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(base(5e4, 2.0) * F, rel=1e-9)


@pytest.mark.parametrize("T_pc, branch", [
    (599.0, "n2"),   # E = -1/100 = -0.01
    (601.0, "n1"),   # E = 1/100 = 0.01
    (699.0, "n1"),   # E = 99/100 = 0.99
    (701.0, "one"),  # E = 101/100 = 1.01
])
def test_branch_selection_near_limits(T_pc, branch):
    # Pr_pc = 1.5, Cp ratio = 1.5, base = 283.938
    # n2: F = 2.134475, Nu = 606.06
    # n1: F = 0.713940, Nu = 202.71
    # one: F = 1, Nu = 283.938
    F = {
        "n2": 1.5**(1.44*(1 + 1/1.5) - 0.53),
        "n1": 0.67 * 1.5**-0.05 * 1.5**(-0.77*(1 + 1/1.5) + 1.49),
        "one": 1.0,
    }[branch]
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(base(1e5, 1.2) * F, rel=1e-9)


def test_result_is_finite_and_positive():
    # Same inputs as the E = 0.5 case; Nu = 202.71 > 0
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert np.isfinite(result)
    assert result > 0

# NOT SETTLED: The leading constant is documented as 0.0138 (the tests follow it), but I recall Yamagata et al. (1972) giving 0.0135, which I would expect and have not verified here; which does the paper print?
# NOT SETTLED: The strict inequalities leave E = (T_pc-T_b)/(T_w-T_b) exactly 0 or 1 unassigned, and the neighbouring branches give different values; which branch includes each endpoint?
# NOT SETTLED: If only some of Pr_pc, Cp_avg, Cp_b, T_b, T_w and T_pc are given, should the function return the uncorrected value, apply what it can, or raise an error?
# NOT SETTLED: T_w = T_b makes E undefined (and the documented Cp_avg formula 0/0); should this return the uncorrected value, pick a branch based on the sign of T_pc-T_b, or raise an error?
