import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_documented_example():
    # D/L*Re*Pr = 0.5/5*100000*1.1 = 11000
    # Nu = 1.86*11000**(1/3) = 1.86*22.2398 = 41.366
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


@pytest.mark.parametrize(
    "Re, Pr, L, Di, expected",
    [
        # 0.1/1*2000*5 = 1000; 1.86*10 = 18.6
        (2000.0, 5.0, 1.0, 0.1, 18.6),
        # 0.05/4*500*20 = 125; 1.86*5 = 9.3
        (500.0, 20.0, 4.0, 0.05, 9.3),
        # 0.01/100*1600*50 = 8; 1.86*2 = 3.72
        (1600.0, 50.0, 100.0, 0.01, 3.72),
        # 0.02/0.4*1080*500 = 27000; 1.86*30 = 55.8
        (1080.0, 500.0, 0.4, 0.02, 55.8),
    ],
)
def test_without_viscosity_correction(Re, Pr, L, Di, expected):
    result = laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di)
    assert result == pytest.approx(expected, rel=1e-12)


def test_equal_viscosities_give_no_correction():
    # (0.001/0.001)**0.14 = 1; Nu = 18.6
    result = laminar_entry_Seider_Tate(
        Re=2000.0, Pr=5.0, L=1.0, Di=0.1, mu=0.001, mu_w=0.001
    )
    assert result == pytest.approx(18.6, rel=1e-12)


def test_bulk_viscosity_higher_than_wall():
    # mu/mu_w = 0.002/0.001 = 2; Nu = 18.6*2**0.14 = 18.6*1.101905 = 20.4954
    result = laminar_entry_Seider_Tate(
        Re=2000.0, Pr=5.0, L=1.0, Di=0.1, mu=0.002, mu_w=0.001
    )
    assert result == pytest.approx(18.6 * 2.0**0.14, rel=1e-12)


def test_bulk_viscosity_lower_than_wall():
    # mu/mu_w = 0.001/0.002 = 0.5; Nu = 18.6*0.5**0.14 = 18.6/1.101905 = 16.8799
    result = laminar_entry_Seider_Tate(
        Re=2000.0, Pr=5.0, L=1.0, Di=0.1, mu=0.001, mu_w=0.002
    )
    assert result == pytest.approx(18.6 * 0.5**0.14, rel=1e-12)


def test_only_viscosity_ratio_matters():
    # both ratios are 4; Nu = 9.3*4**0.14
    first = laminar_entry_Seider_Tate(
        Re=500.0, Pr=20.0, L=4.0, Di=0.05, mu=0.004, mu_w=0.001
    )
    second = laminar_entry_Seider_Tate(
        Re=500.0, Pr=20.0, L=4.0, Di=0.05, mu=4.0, mu_w=1.0
    )
    assert first == pytest.approx(9.3 * 4.0**0.14, rel=1e-12)
    assert second == pytest.approx(9.3 * 4.0**0.14, rel=1e-12)


def test_only_diameter_to_length_ratio_matters():
    # D/L = 0.1 in both cases; Nu = 18.6
    result = laminar_entry_Seider_Tate(Re=2000.0, Pr=5.0, L=25.0, Di=2.5)
    assert result == pytest.approx(18.6, rel=1e-12)


@pytest.mark.parametrize("Re", [10.0, 300.0, 2000.0])
def test_matches_equation_over_range_of_re(Re):
    # Nu = 1.86*(0.03/2*Re*7)**(1/3)*(0.0009/0.0006)**0.14
    expected = 1.86 * np.cbrt(0.03 / 2.0 * Re * 7.0) * np.power(1.5, 0.14)
    result = laminar_entry_Seider_Tate(
        Re=Re, Pr=7.0, L=2.0, Di=0.03, mu=0.0009, mu_w=0.0006
    )
    assert result == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the example uses Re=100000, I would expect a laminar value, because this is turbulent flow and also breaks the stated Re < 10000 limit.
# LOOKS WRONG: the Reynolds number limit is stated as 10000, I would expect about 2100 to 2300, because pipe flow above that is not laminar.
# LOOKS WRONG: Pr is to be "no more than liquid metals" with an upper bound of 16700, I would expect liquid metals to mark a low-Pr limit, because their Pr is far below 1.
# LOOKS WRONG: the lower Pr limit is stated as 0.7, I would expect 0.48, which is the limit usually quoted for the Sieder-Tate laminar correlation.
# LOOKS WRONG: the function name says "Seider_Tate", I would expect "Sieder_Tate", because the cited author is E. N. Sieder.
# NOT SETTLED: if only one of mu and mu_w is given, should the function omit the viscosity correction or reject the input?
