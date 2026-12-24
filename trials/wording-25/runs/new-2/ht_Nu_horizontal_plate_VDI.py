import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring gives no Nusselt equations, so these are the VDI Heat Atlas
# (section F2) horizontal plate correlations that it cites, with Ra = Gr*Pr:
#   buoyancy-assisted, laminar   (Ra*f2 < 7e4):  Nu = 0.766*(Ra*f2)**(1/5)
#   buoyancy-assisted, turbulent (Ra*f2 >= 7e4): Nu = 0.15*(Ra*f2)**(1/3)
#   not assisted:                                Nu = 0.6*(Ra*f1)**(1/5)
#   f2 = (1 + (0.322/Pr)**(11/20))**(-20/11)
#   f1 = (1 + (0.492/Pr)**(9/16))**(-16/9)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_upper_laminar_air():
    # Ra = 0.7*1e4 = 7000; f2 = 0.40126; Ra*f2 = 2808.8 (< 7e4)
    # Nu = 0.766*2808.8**0.2 = 0.766*4.894 = 3.749
    expected = 0.766 * (7000.0 * f2(0.7)) ** 0.2
    assert expected == pytest.approx(3.749, rel=1e-3)
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True) == pytest.approx(expected, rel=1e-8)


def test_upper_turbulent_air():
    # Ra = 0.7*1e9 = 7e8; f2 = 0.40126; Ra*f2 = 2.8088e8 (> 7e4)
    # Nu = 0.15*(2.8088e8)**(1/3) = 0.15*654.9 = 98.24
    expected = 0.15 * (7e8 * f2(0.7)) ** (1.0 / 3.0)
    assert expected == pytest.approx(98.24, rel=1e-3)
    assert Nu_horizontal_plate_VDI(0.7, 1e9, buoyancy=True) == pytest.approx(expected, rel=1e-8)


def test_upper_turbulent_water():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.70804; Ra*f2 = 1.25913e9
    # Nu = 0.15*(1.25913e9)**(1/3) = 0.15*1079.8 = 161.97
    expected = 0.15 * (5.54 * 3.21e8 * f2(5.54)) ** (1.0 / 3.0)
    assert expected == pytest.approx(161.97, rel=1e-3)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True) == pytest.approx(expected, rel=1e-8)


def test_lower_air():
    # Ra = 7000; f1 = 0.34484; Ra*f1 = 2413.9
    # Nu = 0.6*2413.9**0.2 = 0.6*4.748 = 2.849
    expected = 0.6 * (7000.0 * f1(0.7)) ** 0.2
    assert expected == pytest.approx(2.849, rel=1e-3)
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=False) == pytest.approx(expected, rel=1e-8)


def test_lower_water_documented_example():
    # Ra = 1.77834e9; f1 = 0.66668; Ra*f1 = 1.18558e9
    # Nu = 0.6*(1.18558e9)**0.2 = 0.6*65.28 = 39.169
    expected = 0.6 * (5.54 * 3.21e8 * f1(5.54)) ** 0.2
    assert expected == pytest.approx(39.16864971535617, rel=1e-8)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False) == pytest.approx(expected, rel=1e-8)


def test_default_is_buoyancy_assisted():
    # Same case as test_upper_laminar_air: Nu = 3.749
    expected = 0.766 * (7000.0 * f2(0.7)) ** 0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e4) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("Pr", [0.02, 0.7, 7.0, 100.0])
def test_upper_laminar_prandtl_dependence(Pr):
    # Ra = 1000 and f2 < 1, so Ra*f2 < 7e4; Nu = 0.766*(1000*f2)**0.2
    expected = 0.766 * (1000.0 * f2(Pr)) ** 0.2
    assert Nu_horizontal_plate_VDI(Pr, 1000.0 / Pr, buoyancy=True) == pytest.approx(expected, rel=1e-8)


# LOOKS WRONG: the example gives 203.897 for buoyancy=True at Pr=5.54, Gr=3.21e8, but VDI gives 161.97; 203.897 matches f2 with exponent +20/11 instead of -20/11, which suggests a sign error.
# LOOKS WRONG: the documentation is said to state the implemented equation but gives no Nusselt equations, Prandtl functions, transition value or validity range; these should be written out so the results can be checked.
# LOOKS WRONG: the buoyancy-enhanced correlations are attributed to Stewartson (1958), a theoretical laminar boundary-layer analysis; I would expect the VDI Heat Atlas or its underlying correlation source, since that paper does not fit a laminar/turbulent empirical pair.

# WORDING: "recommened" should be "recommended".
# WORDING: "the equations there not quite the same" should be "the equations there are not quite the same".
