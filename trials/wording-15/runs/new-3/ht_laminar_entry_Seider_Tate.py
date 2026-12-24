import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_documented_example():
    # D/L*Re*Pr = 0.5/5*100000*1.1 = 11000
    # 1.86*11000^(1/3) = 1.86*22.239801 = 41.366030
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


def test_exact_cube_without_viscosity_correction():
    # D/L*Re*Pr = 0.1/1*1000*10 = 1000; 1000^(1/3) = 10
    # Nu = 1.86*10 = 18.6
    result = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=1, Di=0.1)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_general_value_without_viscosity_correction():
    # D/L*Re*Pr = 0.05/2.5*1500*5 = 150; 150^(1/3) = 5.313293
    # Nu = 1.86*5.313293 = 9.882725
    result = laminar_entry_Seider_Tate(Re=1500, Pr=5, L=2.5, Di=0.05)
    assert result == pytest.approx(1.86 * np.cbrt(150.0), rel=1e-12)


def test_bulk_viscosity_twice_wall_viscosity():
    # mu/mu_w = 0.002/0.001 = 2; 2^0.14 = 1.101905
    # Nu = 18.6*1.101905 = 20.49543
    result = laminar_entry_Seider_Tate(
        Re=1000, Pr=10, L=1, Di=0.1, mu=0.002, mu_w=0.001
    )
    assert result == pytest.approx(18.6 * 2.0**0.14, rel=1e-12)


def test_bulk_viscosity_half_wall_viscosity():
    # mu/mu_w = 0.001/0.002 = 0.5; 0.5^0.14 = 0.907519
    # Nu = 18.6*0.907519 = 16.87985
    result = laminar_entry_Seider_Tate(
        Re=1000, Pr=10, L=1, Di=0.1, mu=0.001, mu_w=0.002
    )
    assert result == pytest.approx(18.6 * 0.5**0.14, rel=1e-12)


def test_non_integer_viscosity_ratio():
    # mu/mu_w = 8e-4/3e-4 = 8/3; (8/3)^0.14 = 1.147192
    # Nu = 9.882725*1.147192 = 11.33738
    result = laminar_entry_Seider_Tate(
        Re=1500, Pr=5, L=2.5, Di=0.05, mu=8e-4, mu_w=3e-4
    )
    expected = 1.86 * np.cbrt(150.0) * (8.0 / 3.0) ** 0.14
    assert result == pytest.approx(expected, rel=1e-12)


def test_equal_viscosities_give_no_correction():
    # mu/mu_w = 1; 1^0.14 = 1; Nu = 18.6
    result = laminar_entry_Seider_Tate(
        Re=1000, Pr=10, L=1, Di=0.1, mu=0.001, mu_w=0.001
    )
    assert result == pytest.approx(18.6, rel=1e-12)


def test_depends_on_diameter_to_length_ratio():
    # Both have D/L = 0.1, so D/L*Re*Pr = 1000 and Nu = 1.86*10 = 18.6
    small = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=0.2, Di=0.02)
    large = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=20, Di=2)
    assert small == pytest.approx(18.6, rel=1e-12)
    assert large == pytest.approx(18.6, rel=1e-12)


# LOOKS WRONG: the notes say Re should be less than 10000, I would expect a laminar limit of about 2100-2300, because pipe flow above that is not laminar and the method is stated to be for laminar flow.
# LOOKS WRONG: the example uses Re=100000, I would expect a laminar value such as Re=1000, because it is turbulent and also exceeds the documented limit of 10000.
# LOOKS WRONG: no lower limit is given for the entry-region group, I would expect (Re*Pr*D/L)^(1/3)*(mu/mu_w)^0.14 of at least about 2, because for long pipes the equation falls below the fully developed laminar value (Nu = 3.66 at constant wall temperature).

# NOT SETTLED: only one of mu or mu_w may be supplied, so should the function omit the viscosity correction silently or reject the input?

# WORDING: "Seider" in the function name, and "Prandlt" in the notes, should be "Sieder" and "Prandtl".
# WORDING: "no more than liquid metals" is misleading because liquid metals have very low Pr; the upper end of 16700 corresponds to very viscous liquids such as heavy oils.
