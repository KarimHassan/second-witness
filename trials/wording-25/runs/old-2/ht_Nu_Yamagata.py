import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


RTOL = 1e-10


def base_nu(Re, Pr):
    # Documented leading term: Nu_b = 0.0138 Re^0.85 Pr^0.8 F
    return 0.0138 * Re**0.85 * Pr**0.8


def test_docstring_example():
    # E = (600-650)/(700-650) = -1, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # Nu = 283.938365 * (2080.845/2048.621)^1.87 = 292.3473428
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    np.testing.assert_allclose(result, 292.3473428, rtol=1e-8)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (1e5, 1.2), (5e5, 7.0)])
def test_without_extra_information_no_correction(Re, Pr):
    # F = 1, so Nu = 0.0138 * Re^0.85 * Pr^0.8
    expected = 0.0138 * Re**0.85 * Pr**0.8
    np.testing.assert_allclose(Nu_Yamagata(Re=Re, Pr=Pr), expected, rtol=RTOL)


@pytest.mark.parametrize("Pr_pc, n2", [
    (1.0, 2.35),  # 1.44*(1 + 1/1) - 0.53 = 2.35
    (2.0, 1.63),  # 1.44*(1 + 1/2) - 0.53 = 1.63
    (8.0, 1.09),  # 1.44*(1 + 1/8) - 0.53 = 1.09
])
def test_negative_E_uses_n2(Pr_pc, n2):
    # E = (600-650)/(700-650) = -1
    # F = (6000/3000)^n2 = 2^n2
    expected = base_nu(2e5, 1.5) * 2.0**n2
    result = Nu_Yamagata(Re=2e5, Pr=1.5, Pr_pc=Pr_pc, Cp_avg=6000.0,
                         Cp_b=3000.0, T_b=650.0, T_w=700.0, T_pc=600.0)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("Pr_pc, n1", [
    (1.0, -0.05),    # -0.77*(1 + 1/1) + 1.49 = -0.05
    (2.0, 0.335),    # -0.77*(1 + 1/2) + 1.49 = 0.335
    (8.0, 0.62375),  # -0.77*(1 + 1/8) + 1.49 = 0.62375
])
def test_E_between_zero_and_one_uses_n1(Pr_pc, n1):
    # E = (650-600)/(700-600) = 0.5
    # F = 0.67 * Pr_pc^-0.05 * (6000/3000)^n1
    expected = base_nu(2e5, 1.5) * 0.67 * Pr_pc**-0.05 * 2.0**n1
    result = Nu_Yamagata(Re=2e5, Pr=1.5, Pr_pc=Pr_pc, Cp_avg=6000.0,
                         Cp_b=3000.0, T_b=600.0, T_w=700.0, T_pc=650.0)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("T_pc", [610.0, 690.0])
def test_factor_is_constant_within_middle_regime(T_pc):
    # E = 0.1 or 0.9, both in (0, 1); n1 = -0.77*1.5 + 1.49 = 0.335
    # F = 0.67 * 2^-0.05 * (4500/3000)^0.335
    expected = base_nu(1e5, 2.0) * 0.67 * 2.0**-0.05 * 1.5**0.335
    result = Nu_Yamagata(Re=1e5, Pr=2.0, Pr_pc=2.0, Cp_avg=4500.0,
                         Cp_b=3000.0, T_b=600.0, T_w=700.0, T_pc=T_pc)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


def test_middle_regime_with_cp_avg_below_cp_b():
    # E = 0.5; n1 = 0.335
    # F = 0.67 * 2^-0.05 * (3000/6000)^0.335
    expected = base_nu(1e5, 2.0) * 0.67 * 2.0**-0.05 * 0.5**0.335
    result = Nu_Yamagata(Re=1e5, Pr=2.0, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=6000.0, T_b=600.0, T_w=700.0, T_pc=650.0)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("T_pc", [710.0, 900.0])
def test_E_above_one_has_unit_factor(T_pc):
    # E = 1.1 or 3.0, so F = 1 even though Cp_avg != Cp_b
    # Nu = 0.0138 * (1e5)^0.85 * 1.2^0.8
    expected = base_nu(1e5, 1.2)
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=6000.0,
                         Cp_b=3000.0, T_b=600.0, T_w=700.0, T_pc=T_pc)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


# LOOKS WRONG: the leading constant is stated as 0.0138, but I recall Yamagata et al. (1972) giving 0.0135; check the paper, because these tests and the example follow 0.0138 and do not validate it against the source.
# LOOKS WRONG: the Notes say [2] reported no results and [3] did not test the correlation, then say it was second best in both; these statements contradict each other.

# NOT SETTLED: with only some optional inputs given (e.g. T_b, T_w, T_pc and Pr_pc but no Cp values), should the result be uncorrected, partly corrected (0.67 Pr_pc^-0.05), or an error?
