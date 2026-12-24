import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def test_docstring_example():
    # E = (600-650)/(700-650) = -1 < 0, so the n2 branch applies
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # Nu = 0.0138*1e5^0.85*1.2^0.8*(2080.845/2048.621)^1.87
    #    = 245.4026*1.157031*1.029615 = 292.347
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                     Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert Nu == pytest.approx(292.347342800, rel=1e-9)


def test_without_correction_data():
    # F = 1: Nu = 0.0138*1e5^0.85*1.2^0.8 = 245.4026*1.157031 = 283.938
    expected = 0.0138 * np.power(1e5, 0.85) * np.power(1.2, 0.8)
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Re, Pr", [(2e4, 0.9), (5e4, 2.0), (8e5, 7.5)])
def test_without_correction_data_other_inputs(Re, Pr):
    # F = 1: Nu = 0.0138*Re^0.85*Pr^0.8
    expected = 0.0138 * Re**0.85 * Pr**0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(expected, rel=1e-9)


def test_E_between_zero_and_one():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1 + 1/8) + 1.49 = 0.62375
    # F = 0.67*8^-0.05*(8000/5000)^0.62375 = 0.67*0.901250*1.340665 = 0.809543
    # Nu = 283.938*0.809543 = 229.86
    expected = (0.0138 * 1e5**0.85 * 1.2**0.8
                * 0.67 * 8.0**-0.05 * 1.6**0.62375)
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=8.0, Cp_avg=8000.0, Cp_b=5000.0,
                     T_b=600.0, T_w=700.0, T_pc=650.0)
    assert Nu == pytest.approx(expected, rel=1e-9)


def test_E_between_zero_and_one_equal_heat_capacities():
    # E = 0.5, Cp ratio = 1, so F = 0.67*8^-0.05 = 0.603838
    # Nu = 283.938*0.603838 = 171.45
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 0.67 * 8.0**-0.05
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=8.0, Cp_avg=5000.0, Cp_b=5000.0,
                     T_b=600.0, T_w=700.0, T_pc=650.0)
    assert Nu == pytest.approx(expected, rel=1e-9)


def test_E_greater_than_one():
    # E = (650-600)/(640-600) = 1.25 > 1, so F = 1 and Nu = 283.938
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=8.0, Cp_avg=8000.0, Cp_b=5000.0,
                     T_b=600.0, T_w=640.0, T_pc=650.0)
    assert Nu == pytest.approx(expected, rel=1e-9)


def test_E_negative():
    # E = (650-660)/(700-660) = -0.25 < 0
    # n2 = 1.44*(1 + 1/8) - 0.53 = 1.09
    # F = (3000/5000)^1.09 = 0.573041
    # Nu = 283.938*0.573041 = 162.71
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 0.6**1.09
    Nu = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=8.0, Cp_avg=3000.0, Cp_b=5000.0,
                     T_b=660.0, T_w=700.0, T_pc=650.0)
    assert Nu == pytest.approx(expected, rel=1e-9)


# LOOKS WRONG: the leading constant is stated as 0.0138, but I expect 0.0135 from my recollection of Yamagata et al. (1972) as quoted in reviews; if so, every Nu is about 2.2% high, so check the paper (these tests follow the documented 0.0138).
# LOOKS WRONG: the example uses T_pc=600 K and Pr_pc=1.5 for a method built on supercritical water, but water's pseudocritical temperature lies above its critical temperature of 647 K and Pr there is well above 1.5, so these inputs should not be copied as typical values.

# WORDING: the Notes say the correlation was "not tested" or had "no results reported" in [3] and [2], then report its ranking in both; the database citations should be corrected.
# WORDING: "decrees Celsius" should be "degrees Celsius".
