import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata

RE = 1e5
PR = 1.2
# 0.0138 * (1e5)**0.85 * 1.2**0.8
# = 0.0138 * 17782.7941 * 1.157031 = 283.938
NU_UNCORRECTED = 0.0138 * RE**0.85 * PR**0.8


def test_uncorrected_value():
    result = Nu_Yamagata(Re=RE, Pr=PR)
    # F = 1, so Nu = 283.938
    assert result == pytest.approx(283.938, rel=1e-5)


def test_uncorrected_second_point():
    result = Nu_Yamagata(Re=1e4, Pr=1.0)
    # 0.0138 * 1e4**0.85 * 1 = 0.0138 * 2511.886 = 34.6640
    assert result == pytest.approx(34.6640, rel=1e-5)


def test_documented_example():
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    # E = (600-650)/(700-650) = -1
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)**1.87 = 1.029615
    # Nu = 283.938 * 1.029615 = 292.347
    assert result == pytest.approx(292.347342800, rel=1e-8)


@pytest.mark.parametrize("T_b, T_w, T_pc", [
    (650.0, 700.0, 600.0),  # heating, E = -1
    (650.0, 600.0, 700.0),  # cooling, E = -1
])
def test_negative_E_uses_n2(T_b, T_w, T_pc):
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=2.0, Cp_avg=4000.0, Cp_b=2000.0,
                         T_b=T_b, T_w=T_w, T_pc=T_pc)
    # n2 = 1.44*(1 + 1/2) - 0.53 = 1.63
    # F = 2**1.63 = 3.09513
    # Nu = 283.938 * 3.09513 = 878.83
    assert result == pytest.approx(NU_UNCORRECTED * 2.0**1.63, rel=1e-9)


@pytest.mark.parametrize("T_b, T_w, T_pc", [
    (600.0, 700.0, 650.0),  # heating, E = 0.5
    (700.0, 600.0, 650.0),  # cooling, E = 0.5
    (600.0, 700.0, 610.0),  # E = 0.1
    (600.0, 700.0, 690.0),  # E = 0.9
])
def test_intermediate_E_uses_n1(T_b, T_w, T_pc):
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=2.0, Cp_avg=4000.0, Cp_b=2000.0,
                         T_b=T_b, T_w=T_w, T_pc=T_pc)
    # n1 = -0.77*(1 + 1/2) + 1.49 = 0.335
    # F = 0.67 * 2**-0.05 * 2**0.335 = 0.67 * 2**0.285 = 0.81633
    # Nu = 283.938 * 0.81633 = 231.79
    expected = NU_UNCORRECTED * 0.67 * 2.0**-0.05 * 2.0**0.335
    assert result == pytest.approx(expected, rel=1e-9)


def test_intermediate_E_unit_cp_ratio_keeps_prefactor():
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=3.0, Cp_avg=3000.0, Cp_b=3000.0,
                         T_b=600.0, T_w=700.0, T_pc=650.0)
    # F = 0.67 * 3**-0.05 * 1 = 0.67 * 0.946546 = 0.634186
    # Nu = 283.938 * 0.634186 = 180.07
    assert result == pytest.approx(NU_UNCORRECTED * 0.67 * 3.0**-0.05, rel=1e-9)


def test_E_above_one_has_no_correction():
    result = Nu_Yamagata(Re=RE, Pr=PR, Pr_pc=2.0, Cp_avg=4000.0, Cp_b=2000.0,
                         T_b=600.0, T_w=650.0, T_pc=700.0)
    # E = (700-600)/(650-600) = 2, so F = 1 and Nu = 283.938
    assert result == pytest.approx(NU_UNCORRECTED, rel=1e-9)


# LOOKS WRONG: the leading constant is stated as 0.0138, but I would expect 0.0135, as I recall Yamagata et al. (1972) giving Nu = 0.0135 Re^0.85 Pr^0.8 F; the example and these tests follow 0.0138, so check the paper.
# LOOKS WRONG: the Notes say [2] reported no results and [3] did not test the correlation, then say it was second best in both; these statements contradict each other and should be checked against those papers.
# LOOKS WRONG: T_b and T_w are annotated as int in the signature, but I would expect float, since they are temperatures in K and are documented as float.
