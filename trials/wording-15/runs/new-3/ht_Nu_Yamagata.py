import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def test_documented_example():
    # E = (600-650)/(700-650) = -1, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # 0.0138 * 1e5^0.85 (17782.794) * 1.2^0.8 (1.157031) = 283.93837
    # F = (2080.845/2048.621)^1.87 = 1.029615; Nu = 292.34734
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-6)


def test_no_optional_data_gives_uncorrected_value():
    # F = 1: Nu = 0.0138 * 1e5^0.85 * 1.2^0.8 = 283.93837
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (5e4, 2.0), (5e5, 7.5)])
def test_uncorrected_reynolds_and_prandtl_dependence(Re, Pr):
    # F = 1: Nu = 0.0138 * Re^0.85 * Pr^0.8
    expected = 0.0138 * np.power(Re, 0.85) * np.power(Pr, 0.8)
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(expected, rel=1e-10)


def test_bulk_and_wall_below_pseudocritical_has_unit_factor():
    # E = (600-500)/(550-500) = 2 > 1, so F = 1 despite Cp_avg != Cp_b
    # Nu = 0.0138 * 1e5^0.85 * 1.2^0.8
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=500, T_w=550, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("T_pc", [620.0, 650.0, 680.0])
def test_pseudocritical_between_bulk_and_wall(T_pc):
    # E = (T_pc-600)/(700-600) = 0.2, 0.5, 0.8
    # n1 = -0.77*(1 + 1/1.5) + 1.49 = -0.77*5/3 + 1.49 = 0.2066666...
    # F = 0.67 * 1.5^-0.05 * (3000/2000)^n1
    n1 = -0.77 * (1 + 1 / 1.5) + 1.49
    F = 0.67 * 1.5**-0.05 * (3000.0 / 2000.0)**n1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * F
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc", [1.0, 4.0, 10.0])
def test_n1_depends_on_pseudocritical_prandtl(Pr_pc):
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1 + 1/Pr_pc) + 1.49: -0.05, 0.5275, 0.643
    # F = 0.67 * Pr_pc^-0.05 * (5000/2500)^n1
    n1 = -0.77 * (1 + 1 / Pr_pc) + 1.49
    F = 0.67 * Pr_pc**-0.05 * 2.0**n1
    expected = 0.0138 * 2e4**0.85 * 3.0**0.8 * F
    result = Nu_Yamagata(Re=2e4, Pr=3.0, Pr_pc=Pr_pc, Cp_avg=5000.0,
                         Cp_b=2500.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc", [1.0, 4.0, 10.0])
def test_bulk_above_pseudocritical(Pr_pc):
    # E = (600-650)/(750-650) = -0.5 < 0
    # n2 = 1.44*(1 + 1/Pr_pc) - 0.53: 2.35, 1.27, 1.054
    # F = (3000/4000)^n2
    n2 = 1.44 * (1 + 1 / Pr_pc) - 0.53
    F = 0.75**n2
    expected = 0.0138 * 2e4**0.85 * 3.0**0.8 * F
    result = Nu_Yamagata(Re=2e4, Pr=3.0, Pr_pc=Pr_pc, Cp_avg=3000.0,
                         Cp_b=4000.0, T_b=650, T_w=750, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


# LOOKS WRONG: the leading constant is stated as 0.0138, but I recall Yamagata et al. (1972) and reviews quoting it giving 0.0135; if so, every Nu is about 2.2% high (the docstring example and these tests use 0.0138, so check the paper).

# NOT SETTLED: when only some of the optional inputs are supplied (e.g. temperatures and Pr_pc but no Cp values), should the function apply the partial factor, return the uncorrected value, or raise?

# WORDING: the Notes say [2] and [3] did not test or report the correlation, then say it ranked second best in them; the first two statements should cite the intended sources or be removed.
# WORDING: "decrees Celsius" should be "degrees Celsius".
