import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def base(Re=1e5, Pr=1.2):
    # Documented leading term: Nu = 0.0138 Re^0.85 Pr^0.8 F, here with F = 1
    return 0.0138 * Re**0.85 * Pr**0.8


def test_documented_example():
    # E = (600-650)/(700-650) = -1 < 0; n2 = 1.44*(1+1/1.5) - 0.53 = 1.87
    # 283.938 * (2080.845/2048.621)**1.87 = 283.938 * 1.029615 = 292.347
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-9)


def test_no_optional_arguments_gives_uncorrected_value():
    # 0.0138 * 1e5**0.85 * 1.2**0.8 = 0.0138 * 17782.794 * 1.157031 = 283.938
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(base(), rel=1e-9)


def test_uncorrected_value_at_other_re_and_pr():
    # 0.0138 * 5e4**0.85 * 2**0.8 = 0.0138 * 9865.64 * 1.741101 = 237.044
    assert Nu_Yamagata(Re=5e4, Pr=2.0) == pytest.approx(base(5e4, 2.0), rel=1e-9)


def test_pseudocritical_above_wall_temperature_gives_F_of_one():
    # E = (650-600)/(640-600) = 1.25 > 1, so F = 1 and Nu = 283.938
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=640, T_pc=650.0)
    assert result == pytest.approx(base(), rel=1e-9)


def test_pseudocritical_between_bulk_and_wall():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1+1/1.5) + 1.49 = 0.206667
    # F = 0.67 * 1.5**-0.05 * 1.5**0.206667 = 0.713942
    # Nu = 283.938 * 0.713942 = 202.716
    n1 = -0.77 * (1 + 1/1.5) + 1.49
    expected = base() * 0.67 * 1.5**-0.05 * (3000.0/2000.0)**n1
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_bulk_above_pseudocritical():
    # E = (650-660)/(700-660) = -0.25 < 0; n2 = 1.87
    # F = 0.5**1.87 = 0.273574; Nu = 283.938 * 0.273574 = 77.678
    n2 = 1.44 * (1 + 1/1.5) - 0.53
    expected = base() * (1000.0/2000.0)**n2
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=1000.0,
                         Cp_b=2000.0, T_b=660, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_middle_range_with_other_pseudocritical_prandtl():
    # E = 0.5; n1 = -0.77*(1+1/4) + 1.49 = 0.5275
    # F = 0.67 * 4**-0.05 * 2**0.5275 = 0.901072; Nu = 255.849
    expected = base() * 0.67 * 4.0**-0.05 * 2.0**0.5275
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=4.0, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_negative_range_with_other_pseudocritical_prandtl():
    # E = -0.25; n2 = 1.44*(1+1/4) - 0.53 = 1.27
    # F = 2**1.27 = 2.411616; Nu = 683.938... from 283.938 * 2.411616 = 684.750
    expected = base() * 2.0**1.27
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=4.0, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=660, T_w=700, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_cooled_wall_with_positive_ratio_below_one():
    # E = (650-700)/(600-700) = 0.5, so the middle expression applies
    # F = 0.713942; Nu = 202.716
    n1 = -0.77 * (1 + 1/1.5) + 1.49
    expected = base() * 0.67 * 1.5**-0.05 * 1.5**n1
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=700, T_w=600, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_result_is_finite_and_positive():
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: the leading constant is stated as 0.0138, I would expect 0.0135, because that is the value I recall for Yamagata et al. (1972); check the paper, since the example and these tests follow 0.0138 and passing them does not validate it.
# LOOKS WRONG: the Notes say [3] considered the correlation but did not test it, then say it was second best in [3]'s database; I would expect only one of these, because they contradict each other.
# LOOKS WRONG: T_b and T_w are annotated as int, I would expect float, because they are temperatures in kelvin and T_pc is annotated as float.
