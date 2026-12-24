import numpy as np
import pytest

from ht.conv_free_immersed import Nu_vertical_cylinder_McAdams_Weiss_Saunders as Nu_func


def check(value, expected):
    assert np.isclose(value, expected, rtol=1e-10, atol=0.0)


def test_laminar_lower_limit_of_range():
    # Ra = 1*1e4 = 1e4; 0.59*(1e4)^0.25 = 0.59*10 = 5.9
    check(Nu_func(1.0, 1e4), 5.9)


def test_laminar_interior_point():
    # Ra = 5*2e7 = 1e8; 0.59*(1e8)^0.25 = 0.59*100 = 59
    check(Nu_func(5.0, 2e7), 59.0)


def test_laminar_low_prandtl():
    # Ra = 0.5*2e4 = 1e4; 0.59*10 = 5.9
    check(Nu_func(0.5, 2e4), 5.9)


def test_turbulent_interior_point():
    # Ra = 8*1e9 = 8e9; 0.13*(8e9)^(1/3) = 0.13*2000 = 260
    check(Nu_func(8.0, 1e9), 260.0)


def test_turbulent_second_point():
    # Ra = 2.7*1e10 = 2.7e10; 0.13*(2.7e10)^(1/3) = 0.13*3000 = 390
    check(Nu_func(2.7, 1e10), 390.0)


def test_turbulent_upper_limit_of_range():
    # Ra = 1*1e12; 0.13*(1e12)^(1/3) = 0.13*1e4 = 1300
    check(Nu_func(1.0, 1e12), 1300.0)


def test_documented_example():
    # Ra = 0.7*2e10 = 1.4e10; 0.13*(1.4e10)^(1/3) = 0.13*2410.14 = 313.3185
    check(Nu_func(0.7, 2e10), 313.31849434277973)


def test_automatic_selection_just_below_transition():
    # Ra = 9.9e8 < 1e9, laminar: 0.59*(9.9e8)^0.25
    check(Nu_func(1.0, 9.9e8), 0.59 * 9.9e8**0.25)


def test_automatic_selection_just_above_transition():
    # Ra = 1.01e9 > 1e9, turbulent: 0.13*(1.01e9)^(1/3)
    check(Nu_func(1.0, 1.01e9), 0.13 * 1.01e9 ** (1.0 / 3.0))


def test_selection_uses_rayleigh_not_grashof_high_prandtl():
    # Gr = 8e8 < 1e9, but Ra = 10*8e8 = 8e9, turbulent: 0.13*2000 = 260
    check(Nu_func(10.0, 8e8), 260.0)


def test_selection_uses_rayleigh_not_grashof_low_prandtl():
    # Gr = 1e10 > 1e9, but Ra = 0.01*1e10 = 1e8, laminar: 0.59*100 = 59
    check(Nu_func(0.01, 1e10), 59.0)


def test_forced_laminar_in_turbulent_range():
    # Ra = 1e10; 0.59*(1e10)^0.25 = 0.59*316.22776601683796 = 186.5743819499344
    check(Nu_func(1.0, 1e10, turbulent=False), 186.5743819499344)


def test_forced_turbulent_in_laminar_range():
    # Ra = 1e6; 0.13*(1e6)^(1/3) = 0.13*100 = 13
    check(Nu_func(1.0, 1e6, turbulent=True), 13.0)


def test_forced_turbulent_matches_automatic_in_turbulent_range():
    # Ra = 8e9; 0.13*2000 = 260
    check(Nu_func(8.0, 1e9, turbulent=True), 260.0)


def test_forced_laminar_matches_automatic_in_laminar_range():
    # Ra = 1e8; 0.59*100 = 59
    check(Nu_func(5.0, 2e7, turbulent=False), 59.0)


@pytest.mark.parametrize("Pr, Gr", [(0.1, 1e9), (1.0, 1e8), (100.0, 1e6)])
def test_depends_on_product_of_prandtl_and_grashof(Pr, Gr):
    # Ra = Pr*Gr = 1e8 in every case; 0.59*100 = 59
    check(Nu_func(Pr, Gr), 59.0)

# NOT SETTLED: At exactly Ra = 1e9 both documented ranges are strict (laminar gives about 104.92, turbulent 130); which branch should automatic selection use?
# NOT SETTLED: For Ra < 1e4 the notes refer to a graph that is not included, and Ra > 1e12 is also outside the range; should the function extrapolate the nearest power law (as I would expect, since no warning is given) or return something else?
