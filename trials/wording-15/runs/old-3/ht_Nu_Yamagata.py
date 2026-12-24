import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def base_nu(Re, Pr):
    # Documented: Nu_b = 0.0138 Re^0.85 Pr^0.8 F, here without F
    return 0.0138 * Re**0.85 * Pr**0.8


def test_docstring_example():
    # E = (600-650)/(700-650) = -1 < 0
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.029616
    # Nu = 0.0138 * 17782.794 * 1.157031 * 1.029616 = 292.3473
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-8)


def test_without_optional_information_has_no_correction():
    # F = 1; Nu = 0.0138 * 17782.794 * 1.157031 = 283.938
    expected = base_nu(1e5, 1.2)
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=1e-10)


def test_ratio_above_one_gives_unit_factor():
    # E = (650-600)/(620-600) = 2.5 > 1, so F = 1 although Cp_avg/Cp_b = 1.5
    # Nu = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=620, T_pc=650.0)
    assert result == pytest.approx(base_nu(1e5, 1.2), rel=1e-10)


def test_ratio_between_zero_and_one():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1 + 1/2) + 1.49 = 0.335
    # F = 0.67 * 2^-0.05 * (3000/2000)^0.335, about 0.7413
    # Nu = 283.938 * F, about 210.5
    expected = base_nu(1e5, 1.2) * 0.67 * 2.0**-0.05 * 1.5**0.335
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_negative_ratio():
    # E = (650-660)/(700-660) = -0.25
    # n2 = 1.44*(1 + 1/2) - 0.53 = 1.63
    # F = (1000/2000)^1.63, about 0.3231
    # Nu = 283.938 * F, about 91.7
    expected = base_nu(1e5, 1.2) * 0.5**1.63
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=1000.0,
                         Cp_b=2000.0, T_b=660, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc, n1", [
    (1.0, -0.05),  # -0.77*(1 + 1/1) + 1.49
    (4.0, 0.5275),  # -0.77*(1 + 1/4) + 1.49
    (10.0, 0.643),  # -0.77*(1 + 1/10) + 1.49
])
def test_intermediate_regime_exponent_depends_on_Pr_pc(Pr_pc, n1):
    # E = (650-640)/(690-640) = 0.2
    # Nu = 0.0138 * Re^0.85 * Pr^0.8 * 0.67 * Pr_pc^-0.05 * 2.5^n1
    expected = base_nu(5e4, 2.0) * 0.67 * Pr_pc**-0.05 * 2.5**n1
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=Pr_pc, Cp_avg=5000.0,
                         Cp_b=2000.0, T_b=640, T_w=690, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc, n2", [
    (1.0, 2.35),  # 1.44*(1 + 1/1) - 0.53
    (4.0, 1.27),  # 1.44*(1 + 1/4) - 0.53
    (10.0, 1.054),  # 1.44*(1 + 1/10) - 0.53
])
def test_negative_regime_exponent_depends_on_Pr_pc(Pr_pc, n2):
    # E = (650-670)/(720-670) = -0.4
    # Nu = 0.0138 * Re^0.85 * Pr^0.8 * (1600/2000)^n2
    expected = base_nu(5e4, 2.0) * 0.8**n2
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=Pr_pc, Cp_avg=1600.0,
                         Cp_b=2000.0, T_b=670, T_w=720, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (2.5e5, 3.0), (8e5, 7.0)])
def test_reynolds_and_prandtl_dependence(Re, Pr):
    # F = 1; Nu = 0.0138 * Re^0.85 * Pr^0.8
    result = Nu_Yamagata(Re=Re, Pr=Pr)
    assert np.isclose(result, base_nu(Re, Pr), rtol=1e-10, atol=0.0)


# LOOKS WRONG: the leading constant is stated as 0.0138, but I would expect 0.0135, the value I recall for Yamagata et al. (1972) in published reviews; the example and these tests follow 0.0138, so passing them does not validate it against the paper, which should be checked.
# LOOKS WRONG: the Notes say [3] considered but did not test the correlation and also ranked it second best there, and say [2] reported no results while also giving an 11.5% MAD ranking from [2]; I would expect one consistent account of each source, possibly with different reference numbers.
# LOOKS WRONG: T_b and T_w are annotated as int, but I would expect float, because they are temperatures in K and T_pc is annotated as float.
