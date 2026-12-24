import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


RE = 1e5
PR = 1.2

# 0.0138 * (1e5)^0.85 * 1.2^0.8
# = 0.0138 * 17782.794 * 1.157031 = 283.94
NU_BASE = 0.0138 * RE**0.85 * PR**0.8


def test_documented_example():
    # E = (600-650)/(700-650) = -1, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.029616
    # Nu = 283.94 * 1.029616 = 292.347
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-9)


def test_without_correction_information():
    # F = 1, so Nu = 283.94
    assert Nu_Yamagata(Re=RE, Pr=PR) == pytest.approx(NU_BASE, rel=1e-9)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (5e4, 1.0), (5e5, 3.0), (1e6, 7.0)])
def test_reynolds_and_prandtl_dependence(Re, Pr):
    # Nu = 0.0138 * Re^0.85 * Pr^0.8, with F = 1
    expected = 0.0138 * Re**0.85 * Pr**0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(expected, rel=1e-9)


def test_ratio_above_one_has_unit_factor():
    # E = (650-500)/(550-500) = 3 > 1, so F = 1 and Nu = 283.94
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=500, T_w=550, T_pc=650.0)
    assert result == pytest.approx(NU_BASE, rel=1e-9)


def test_ratio_between_zero_and_one():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1 + 1/2) + 1.49 = 0.335
    # F = 0.67 * 2^-0.05 * (3000/2000)^0.335
    #   = 0.67 * 0.965936 * 1.145488 = 0.741334
    # Nu = 283.94 * 0.741334 = 210.49
    expected = NU_BASE * 0.67 * 2.0**-0.05 * 1.5**0.335
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_intermediate_regime_with_equal_heat_capacities():
    # E = 0.5, Cp_avg/Cp_b = 1
    # F = 0.67 * 1.5^-0.05 = 0.656555
    # Nu = 283.94 * 0.656555 = 186.42
    expected = NU_BASE * 0.67 * 1.5**-0.05
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=1.5, Cp_avg=2500.0,
                         Cp_b=2500.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_negative_ratio_bulk_above_pseudocritical():
    # E = (650-660)/(700-660) = -0.25
    # n2 = 1.44*(1 + 1/2) - 0.53 = 1.63
    # F = (1500/2000)^1.63 = 0.625676
    # Nu = 283.94 * 0.625676 = 177.65
    expected = NU_BASE * 0.75**1.63
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=2.0, Cp_avg=1500.0,
                         Cp_b=2000.0, T_b=660, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("T_pc", [610.0, 650.0, 690.0])
def test_intermediate_factor_independent_of_position_within_regime(T_pc):
    # 0 < E < 1 for each T_pc; E does not appear in F
    # n1 = -0.77*(1 + 1/1.25) + 1.49 = 0.104
    # F = 0.67 * 1.25^-0.05 * 2^0.104
    expected = NU_BASE * 0.67 * 1.25**-0.05 * 2.0**0.104
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=1.25, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert np.isclose(result, expected, rtol=1e-9, atol=0.0)


# LOOKS WRONG: the leading constant is stated as 0.0138, I would expect 0.0135, because that is the value I recall for Yamagata et al. (1972); check the paper, since these tests and the docstring example follow 0.0138.
# LOOKS WRONG: the Notes say the correlation was "considered but not tested" in [3] and also "the second best" in [3], I would expect only one of these (or different reference numbers), because they contradict each other.
# LOOKS WRONG: the example uses T_pc=600 K, I would expect a value above 647 K for water, because a pseudocritical temperature at supercritical pressure lies above the critical temperature.

# NOT SETTLED: only some of the correction inputs may be supplied (e.g. T_b, T_w, T_pc without Cp_avg, Cp_b or Pr_pc); should the function then return the uncorrected value or reject the call?
