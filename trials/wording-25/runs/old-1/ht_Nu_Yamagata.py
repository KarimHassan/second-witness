import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def base(Re, Pr):
    # Nu_b = 0.0138 Re^0.85 Pr^0.8 F, with F = 1
    return 0.0138 * np.power(Re, 0.85) * np.power(Pr, 0.8)


def n1(Pr_pc):
    return -0.77 * (1.0 + 1.0 / Pr_pc) + 1.49


def n2(Pr_pc):
    return 1.44 * (1.0 + 1.0 / Pr_pc) - 0.53


def test_no_optional_arguments_gives_uncorrected_value():
    # 0.0138 * 1e5^0.85 (17782.794) * 1.2^0.8 (1.157031) = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2)
    assert result == pytest.approx(base(1e5, 1.2), rel=1e-9)
    assert result == pytest.approx(283.938, rel=1e-5)


def test_documented_example():
    # E = (600-650)/(700-650) = -1; n2 = 1.44*(1+1/1.5)-0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.029616; Nu = 283.938*F = 292.347
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-6)


def test_negative_temperature_ratio_uses_n2():
    # E = -1; F = 1.5^1.87 = 2.134473; Nu = 283.938*2.134473 = 606.059
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(base(1e5, 1.2) * 1.5**n2(1.5), rel=1e-9)
    assert result == pytest.approx(606.059, rel=1e-5)


def test_intermediate_temperature_ratio_uses_n1_and_prefactor():
    # E = (650-600)/(700-600) = 0.5; n1 = -0.77*(5/3)+1.49 = 0.206667
    # F = 0.67*1.5^-0.05 (0.979931) * 1.5^0.206667 (1.087407) = 0.713941
    # Nu = 283.938*0.713941 = 202.715
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    expected = base(1e5, 1.2) * 0.67 * 1.5**-0.05 * 1.5**n1(1.5)
    assert result == pytest.approx(expected, rel=1e-9)
    assert result == pytest.approx(202.715, rel=1e-5)


def test_temperature_ratio_above_one_has_no_correction():
    # E = (600-500)/(550-500) = 2; F = 1; Nu = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=500, T_w=550, T_pc=600.0)
    assert result == pytest.approx(base(1e5, 1.2), rel=1e-9)


def test_negative_branch_second_parameter_set():
    # base = 0.0138 * 5e4^0.85 (9865.63) * 2^0.8 (1.741101) = 237.044
    # n2 = 1.44*(4/3)-0.53 = 1.39; F = 0.8^1.39 = 0.733323; Nu = 173.830
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=3.0, Cp_avg=4000.0,
                         Cp_b=5000.0, T_b=660, T_w=700, T_pc=650.0)
    assert result == pytest.approx(base(5e4, 2.0) * 0.8**n2(3.0), rel=1e-9)
    assert result == pytest.approx(173.830, rel=1e-4)


def test_intermediate_branch_second_parameter_set():
    # n1 = -0.77*(4/3)+1.49 = 0.463333
    # F = 0.67*3^-0.05 (0.946551) * 0.8^0.463333 (0.901775) = 0.571896
    # Nu = 237.044*0.571896 = 135.565
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=3.0, Cp_avg=4000.0,
                         Cp_b=5000.0, T_b=630, T_w=700, T_pc=650.0)
    expected = base(5e4, 2.0) * 0.67 * 3.0**-0.05 * 0.8**n1(3.0)
    assert result == pytest.approx(expected, rel=1e-9)
    assert result == pytest.approx(135.565, rel=1e-4)


def test_intermediate_branch_keeps_prefactor_when_cp_ratio_is_one():
    # F = 0.67*1.5^-0.05 = 0.656554; Nu = 283.938*0.656554 = 186.421
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(186.421, rel=1e-5)


def test_just_below_zero_temperature_ratio():
    # E = (599-600)/(700-600) = -0.01; F = 1.5^1.87; Nu = 606.059
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=599.0)
    assert result == pytest.approx(606.059, rel=1e-5)


@pytest.mark.parametrize("T_pc", [601.0, 699.0])
def test_just_inside_intermediate_range(T_pc):
    # E = 0.01 or 0.99; F = 0.713941; Nu = 202.715
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(202.715, rel=1e-5)


def test_just_above_one_temperature_ratio():
    # E = (701-600)/(700-600) = 1.01; F = 1; Nu = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=701.0)
    assert result == pytest.approx(283.938, rel=1e-5)


def test_reynolds_number_exponent():
    # Nu(2e5)/Nu(1e5) = 2^0.85 = 1.802501
    ratio = Nu_Yamagata(Re=2e5, Pr=1.2) / Nu_Yamagata(Re=1e5, Pr=1.2)
    assert ratio == pytest.approx(2.0**0.85, rel=1e-9)


# LOOKS WRONG: the leading constant is 0.0138 (the example reproduces it), I would expect 0.0135, because that is the value I recall for the Yamagata et al. (1972) correlation; check it against the paper, as these tests follow the documented 0.0138.
# LOOKS WRONG: the Notes say [2] considered the correlation but reported no results, and also that it was second best in [2] with a MAD of 11.5%; I would expect only one of these, or different citations, because they contradict each other.
# LOOKS WRONG: the Notes say the correlation was not tested on the database in [3], and also that it was second best there; I would expect one of these to cite another source, because an untested correlation cannot be ranked.
# LOOKS WRONG: T_b and T_w are annotated as int, I would expect float, because they are documented as float temperatures in K and are usually non-integer.
