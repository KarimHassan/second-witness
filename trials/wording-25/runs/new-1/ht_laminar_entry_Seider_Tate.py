import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_perfect_cube_without_viscosity_correction():
    # (D/L)*Re*Pr = (0.1/1)*1000*10 = 1000; 1000^(1/3) = 10; 1.86*10 = 18.6
    result = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=1, Di=0.1)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_short_group_value_of_eight():
    # (0.02/2)*800*1 = 8; 8^(1/3) = 2; 1.86*2 = 3.72
    result = laminar_entry_Seider_Tate(Re=800, Pr=1, L=2, Di=0.02)
    assert result == pytest.approx(3.72, rel=1e-12)


def test_group_value_of_twenty_seven():
    # (0.027/10)*2000*5 = 27; 27^(1/3) = 3; 1.86*3 = 5.58
    result = laminar_entry_Seider_Tate(Re=2000, Pr=5, L=10, Di=0.027)
    assert result == pytest.approx(5.58, rel=1e-12)


def test_documented_example():
    # (0.5/5)*100000*1.1 = 11000; 11000^(1/3) = 22.23980; 1.86*22.23980 = 41.36603
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


def test_bulk_viscosity_higher_than_wall():
    # 18.6 * (2e-3/1e-3)^0.14 = 18.6 * 1.101905 = 20.49543
    result = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=1, Di=0.1, mu=2e-3, mu_w=1e-3)
    assert result == pytest.approx(18.6 * 2.0**0.14, rel=1e-12)


def test_bulk_viscosity_lower_than_wall():
    # 18.6 * (1e-3/2e-3)^0.14 = 18.6 * 0.907519 = 16.87985
    result = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=1, Di=0.1, mu=1e-3, mu_w=2e-3)
    assert result == pytest.approx(18.6 * 0.5**0.14, rel=1e-12)


def test_equal_viscosities_give_no_correction():
    # (mu/mu_w) = 1; 1^0.14 = 1; result = 18.6
    result = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=1, Di=0.1, mu=5e-4, mu_w=5e-4)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_length_scaling():
    # L multiplied by 8: group goes from 1000 to 125; 125^(1/3) = 5; 1.86*5 = 9.3
    result = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=8, Di=0.1)
    assert result == pytest.approx(9.3, rel=1e-12)


def test_diameter_scaling():
    # Di multiplied by 8: group = 8000; 8000^(1/3) = 20; 1.86*20 = 37.2
    result = laminar_entry_Seider_Tate(Re=1000, Pr=10, L=1, Di=0.8)
    assert result == pytest.approx(37.2, rel=1e-12)


def test_matches_equation_over_range_of_inputs():
    for Re in np.array([100.0, 500.0, 2000.0]):
        for Pr in np.array([0.8, 7.0, 500.0]):
            # Direct evaluation of 1.86*(D/L*Re*Pr)^(1/3)*(mu/mu_w)^0.14
            expected = 1.86 * np.cbrt(0.025 / 3.0 * Re * Pr) * (3e-3 / 1.2e-3) ** 0.14
            result = laminar_entry_Seider_Tate(
                Re=float(Re), Pr=float(Pr), L=3.0, Di=0.025, mu=3e-3, mu_w=1.2e-3
            )
            assert result == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the example uses Re=100000, I would expect a laminar value, because it breaks both the stated Re < 10000 limit and the laminar premise.
# LOOKS WRONG: the Notes allow Re up to 10000, I would expect a limit near 2300, because pipe flow above that is generally not laminar.
# LOOKS WRONG: Pr is bounded by "air" and "liquid metals", I would expect the upper end to be described as viscous oils, because liquid metals have very low Pr (about 0.01), not 16700.
# LOOKS WRONG: no lower limit on the entry-region group is given, I would expect (Re*Pr*D/L)^(1/3)*(mu/mu_w)^0.14 >= 2 as cited in textbooks, because for long pipes the equation falls below the fully developed Nu of 3.66.
# NOT SETTLED: only one of mu and mu_w supplied; should the viscosity correction be silently omitted or the call rejected?
# WORDING: "Seider" in the function name is a misspelling; it should be "Sieder".
# WORDING: "this equation is provides very false results" should be "this equation provides very false results".
