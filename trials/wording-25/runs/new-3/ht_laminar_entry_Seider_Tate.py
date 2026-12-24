import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_clean_cube_without_viscosity_correction():
    # (D/L)*Re*Pr = (0.125/1)*1000*8 = 1000; 1000^(1/3) = 10
    # Nu = 1.86*10 = 18.6
    Nu = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=1.0, Di=0.125)
    assert Nu == pytest.approx(18.6, rel=1e-12)


def test_second_clean_cube():
    # (D/L)*Re*Pr = (0.02/2)*1600*4 = 64; 64^(1/3) = 4
    # Nu = 1.86*4 = 7.44
    Nu = laminar_entry_Seider_Tate(Re=1600.0, Pr=4.0, L=2.0, Di=0.02)
    assert Nu == pytest.approx(7.44, rel=1e-12)


def test_documented_example():
    # (0.5/5)*100000*1.1 = 11000; 11000^(1/3) = 22.2398...
    # Nu = 1.86*22.2398... = 41.366029684589265
    Nu = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert Nu == pytest.approx(41.366029684589265, rel=1e-12)


def test_heating_viscosity_correction():
    # Base Nu = 18.6; mu/mu_w = 0.002/0.001 = 2
    # Nu = 18.6*2^0.14 = 18.6*1.101905 = 20.4954...
    Nu = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=1.0, Di=0.125,
                                  mu=0.002, mu_w=0.001)
    assert Nu == pytest.approx(18.6 * 2.0**0.14, rel=1e-12)


def test_cooling_viscosity_correction():
    # Base Nu = 18.6; mu/mu_w = 0.001/0.002 = 0.5
    # Nu = 18.6*0.5^0.14 = 18.6/1.101905 = 16.880...
    Nu = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=1.0, Di=0.125,
                                  mu=0.001, mu_w=0.002)
    assert Nu == pytest.approx(18.6 * 0.5**0.14, rel=1e-12)


def test_equal_viscosities_give_no_correction():
    # mu/mu_w = 1; 1^0.14 = 1; Nu = 18.6
    Nu = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=1.0, Di=0.125,
                                  mu=0.0007, mu_w=0.0007)
    assert Nu == pytest.approx(18.6, rel=1e-12)


def test_length_dependence():
    # L = 8 m: (0.125/8)*1000*8 = 125; 125^(1/3) = 5
    # Nu = 1.86*5 = 9.3
    Nu = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=8.0, Di=0.125)
    assert Nu == pytest.approx(9.3, rel=1e-12)


@pytest.mark.parametrize("Re, Pr, L, Di", [
    (100.0, 0.7, 0.5, 0.01),
    (500.0, 7.0, 3.0, 0.025),
    (2000.0, 1000.0, 10.0, 0.05),
])
def test_matches_equation_over_several_inputs(Re, Pr, L, Di):
    # Nu = 1.86*cbrt((Di/L)*Re*Pr), with no viscosity correction
    expected = 1.86 * np.cbrt(Di / L * Re * Pr)
    Nu = laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di)
    assert Nu == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the example uses Re=100000, I would expect a laminar value such as Re=1000, because this is turbulent flow and also breaks the stated limit of Re < 10000.
# LOOKS WRONG: "Reynolds number should be less than 10000", I would expect a limit of about 2100 to 2300, because the correlation is for laminar pipe flow.
# LOOKS WRONG: "0.7 < Pr < 16700", I would expect 0.48 < Pr < 16700 as commonly quoted for this laminar correlation, because 0.7 is the usual lower limit of the turbulent Sieder-Tate equation.
# LOOKS WRONG: "no less than air and no more than liquid metals", I would expect the upper end to refer to viscous oils, because liquid metals have very low Pr, far below that of air.
# LOOKS WRONG: no lower limit on the Graetz group is stated, I would expect a condition such as (Re*Pr*D/L)^(1/3)*(mu_b/mu_s)^0.14 >= 2, because otherwise Nu falls towards zero in long pipes instead of the fully developed value near 3.66.
# NOT SETTLED: only one of mu and mu_w may be supplied; should the viscosity correction then be silently omitted, or is the call invalid?
# WORDING: "Prandlt number" should be "Prandtl number".
# WORDING: "this equation is provides very false results" should be "this equation provides very inaccurate results".
