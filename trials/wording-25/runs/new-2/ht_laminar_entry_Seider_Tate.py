import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_documented_example():
    # D/L*Re*Pr = 0.5/5*100000*1.1 = 11000
    # 1.86*11000**(1/3) = 1.86*22.2398... = 41.366029684589265
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


def test_perfect_cube_without_viscosities():
    # D/L*Re*Pr = 0.125/1*1000*8 = 1000; cube root = 10; Nu = 1.86*10 = 18.6
    result = laminar_entry_Seider_Tate(Re=1000, Pr=8, L=1, Di=0.125)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_long_narrow_pipe():
    # D/L*Re*Pr = 0.01/10*2000*5 = 10; 10**(1/3) = 2.154434690031884
    # Nu = 1.86*2.154434690031884 = 4.007248523459304
    result = laminar_entry_Seider_Tate(Re=2000, Pr=5, L=10, Di=0.01)
    assert result == pytest.approx(4.007248523459304, rel=1e-12)


def test_bulk_viscosity_greater_than_wall_viscosity():
    # base Nu = 18.6; (2e-3/1e-3)**0.14 = 2**0.14
    result = laminar_entry_Seider_Tate(Re=1000, Pr=8, L=1, Di=0.125,
                                       mu=2e-3, mu_w=1e-3)
    assert result == pytest.approx(18.6 * 2**0.14, rel=1e-12)


def test_bulk_viscosity_less_than_wall_viscosity():
    # base Nu = 18.6; (1e-3/2e-3)**0.14 = 0.5**0.14
    result = laminar_entry_Seider_Tate(Re=1000, Pr=8, L=1, Di=0.125,
                                       mu=1e-3, mu_w=2e-3)
    assert result == pytest.approx(18.6 * 0.5**0.14, rel=1e-12)


def test_equal_viscosities_give_no_correction():
    # (mu/mu_w)**0.14 = 1**0.14 = 1; Nu = 18.6
    result = laminar_entry_Seider_Tate(Re=1000, Pr=8, L=1, Di=0.125,
                                       mu=5e-4, mu_w=5e-4)
    assert result == pytest.approx(18.6, rel=1e-12)


@pytest.mark.parametrize("Re, Pr, L, Di, mu, mu_w", [
    (100.0, 0.7, 0.5, 0.02, 1e-3, 8e-4),
    (500.0, 7.0, 2.0, 0.05, 3e-4, 9e-4),
    (1500.0, 100.0, 3.0, 0.025, 0.1, 0.02),
    (2000.0, 16000.0, 12.0, 0.1, 1.0, 2.5),
])
def test_matches_documented_equation(Re, Pr, L, Di, mu, mu_w):
    # Nu = 1.86*(Di/L*Re*Pr)**(1/3)*(mu/mu_w)**0.14, evaluated directly
    expected = 1.86 * np.cbrt(Di / L * Re * Pr) * np.power(mu / mu_w, 0.14)
    result = laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di,
                                       mu=mu, mu_w=mu_w)
    assert result == pytest.approx(expected, rel=1e-12)


def test_depends_on_diameter_to_length_ratio_only():
    # both have D/L = 0.125, so D/L*Re*Pr = 1000 and Nu = 18.6
    small = laminar_entry_Seider_Tate(Re=1000, Pr=8, L=1, Di=0.125)
    large = laminar_entry_Seider_Tate(Re=1000, Pr=8, L=4, Di=0.5)
    assert small == pytest.approx(18.6, rel=1e-12)
    assert large == pytest.approx(18.6, rel=1e-12)


def test_eightfold_length_halves_nusselt_number():
    # L = 8: D/L*Re*Pr = 1000/8 = 125; cube root = 5; Nu = 1.86*5 = 9.3
    result = laminar_entry_Seider_Tate(Re=1000, Pr=8, L=8, Di=0.125)
    assert result == pytest.approx(9.3, rel=1e-12)

# LOOKS WRONG: the example uses Re=100000 in a laminar correlation, I would expect a laminar value such as Re=1000, because this flow is turbulent and also exceeds the stated limit of 10000.
# LOOKS WRONG: "Reynolds number should be less than 10000", I would expect a limit of about 2100-2300, because pipe flow above that is not laminar.
# LOOKS WRONG: the range "0.7 < Pr < 16700", I would expect 0.48 < Pr < 16700 for the laminar correlation, because 0.7 is the lower limit usually quoted for the turbulent Sieder-Tate equation.
# LOOKS WRONG: Pr is to be "no more than liquid metals", I would expect no such statement, because liquid metals have very low Pr (about 0.01) and this contradicts the upper limit of 16700.
# LOOKS WRONG: no lower limit on the entry-region group is stated, I would expect (Re*Pr*D/L)^(1/3)*(mu_b/mu_s)^0.14 >= 2, because in long pipes the equation falls below the fully developed value of about 3.66.
# NOT SETTLED: only one of mu and mu_w may be supplied; should the function then omit the viscosity correction or reject the input?
# WORDING: "Seider_Tate" in the function name and "Prandlt" in the Notes are misspelled, and should be "Sieder_Tate" and "Prandtl".
# WORDING: "this equation is provides very false results", should be "this equation provides very inaccurate results".
