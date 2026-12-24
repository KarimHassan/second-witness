import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_documented_example():
    # D/L*Re*Pr = 0.1*100000*1.1 = 11000; 1.86*11000**(1/3) = 1.86*22.2398 = 41.366
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


def test_no_viscosity_correction_cube_1000():
    # D/L*Re*Pr = (1/8)*500*16 = 1000; 1000**(1/3) = 10; 1.86*10 = 18.6
    result = laminar_entry_Seider_Tate(Re=500, Pr=16, L=8, Di=1)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_no_viscosity_correction_cube_8000():
    # D/L*Re*Pr = (2/4)*1600*10 = 8000; 8000**(1/3) = 20; 1.86*20 = 37.2
    result = laminar_entry_Seider_Tate(Re=1600, Pr=10, L=4, Di=2)
    assert result == pytest.approx(37.2, rel=1e-12)


def test_viscosity_ratio_greater_than_one():
    # base = 18.6; mu/mu_w = 0.002/0.001 = 2; 18.6*2**0.14 (about 20.495)
    result = laminar_entry_Seider_Tate(Re=500, Pr=16, L=8, Di=1, mu=0.002, mu_w=0.001)
    assert result == pytest.approx(18.6 * 2.0**0.14, rel=1e-12)


def test_viscosity_ratio_less_than_one():
    # base = 18.6; mu/mu_w = 0.001/0.004 = 0.25; 18.6*0.25**0.14 (about 15.319)
    result = laminar_entry_Seider_Tate(Re=500, Pr=16, L=8, Di=1, mu=0.001, mu_w=0.004)
    assert result == pytest.approx(18.6 * 0.25**0.14, rel=1e-12)


def test_equal_viscosities_give_no_correction():
    # mu/mu_w = 1; 1**0.14 = 1; Nu = 18.6
    result = laminar_entry_Seider_Tate(Re=500, Pr=16, L=8, Di=1, mu=0.003, mu_w=0.003)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_length_scaling():
    # D/L*Re*Pr = (1/64)*500*16 = 125; 125**(1/3) = 5; 1.86*5 = 9.3
    result = laminar_entry_Seider_Tate(Re=500, Pr=16, L=64, Di=1)
    assert result == pytest.approx(9.3, rel=1e-12)


@pytest.mark.parametrize("Re, Pr, L, Di, mu, mu_w", [
    (100.0, 0.7, 2.0, 0.02, 1e-3, 5e-4),
    (1500.0, 50.0, 3.0, 0.05, 0.1, 0.03),
    (2000.0, 1000.0, 1.5, 0.01, 0.5, 0.9),
])
def test_general_inputs_match_equation(Re, Pr, L, Di, mu, mu_w):
    # Nu = 1.86 * (Di/L*Re*Pr)^(1/3) * (mu/mu_w)^0.14, evaluated directly
    expected = 1.86 * np.cbrt(Di / L * Re * Pr) * np.power(mu / mu_w, 0.14)
    result = laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di, mu=mu, mu_w=mu_w)
    assert result == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: "Reynolds number should be less than 10000", I would expect a laminar limit of about 2100-2300, because Re near 10000 is not laminar flow in a pipe.
# LOOKS WRONG: the example uses Re=100000, I would expect a laminar value, because it is turbulent and exceeds even the documented limit of 10000.
# LOOKS WRONG: Pr is bounded as "no more than liquid metals" with 0.7 < Pr < 16700, I would expect no such wording, because liquid metals have very low Pr (about 0.01) and high Pr corresponds to viscous oils.
# NOT SETTLED: only one of mu or mu_w may be supplied; should the function omit the viscosity correction silently or reject the input?
