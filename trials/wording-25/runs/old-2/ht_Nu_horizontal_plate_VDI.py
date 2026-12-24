import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring prints no equations, so these are the VDI Heat Atlas (section F2)
# horizontal plate correlations, with Ra = Gr*Pr:
#   buoyancy assisted, laminar:    Nu = 0.766*(Ra*f2)**(1/5),  Ra*f2 < 7e4
#   buoyancy assisted, turbulent:  Nu = 0.15*(Ra*f2)**(1/3),   Ra*f2 > 7e4
#   buoyancy opposed:              Nu = 0.6*(Ra*f1)**(1/5)
#   f1 = (1 + (0.492/Pr)**(9/16))**(-16/9)
#   f2 = (1 + (0.322/Pr)**(11/20))**(-20/11)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_assisted_turbulent_water():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.70806; Ra*f2 = 1.25917e9
    # Nu = 0.15*(1.25917e9)**(1/3) = 0.15*1079.84 = 161.98
    expected = 0.15 * (5.54 * 3.21e8 * f2(5.54)) ** (1.0 / 3.0)
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)
    assert result == pytest.approx(expected, rel=1e-6)


def test_assisted_turbulent_air():
    # Ra = 0.7*1e9 = 7e8; f2 = 0.40126; Ra*f2 = 2.8088e8
    # Nu = 0.15*654.9 = 98.24
    expected = 0.15 * (0.7 * 1e9 * f2(0.7)) ** (1.0 / 3.0)
    result = Nu_horizontal_plate_VDI(0.7, 1e9, buoyancy=True)
    assert result == pytest.approx(expected, rel=1e-6)


def test_assisted_laminar_air():
    # Ra = 0.7*1e4 = 7000; f2 = 0.40126; Ra*f2 = 2808.8
    # Nu = 0.766*2808.8**0.2 = 0.766*4.894 = 3.749
    expected = 0.766 * (0.7 * 1e4 * f2(0.7)) ** 0.2
    result = Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True)
    assert result == pytest.approx(expected, rel=1e-6)


def test_opposed_documented_example():
    # f1 = 0.66670; Ra*f1 = 1.1856e9; Nu = 0.6*65.28 = 39.17
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False)
    assert result == pytest.approx(39.16864971535617, rel=1e-6)
    assert result == pytest.approx(0.6 * (5.54 * 3.21e8 * f1(5.54)) ** 0.2, rel=1e-6)


def test_opposed_air():
    # Ra = 7000; f1 = 0.34484; Ra*f1 = 2413.9
    # Nu = 0.6*2413.9**0.2 = 0.6*4.748 = 2.849
    expected = 0.6 * (0.7 * 1e4 * f1(0.7)) ** 0.2
    result = Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=False)
    assert result == pytest.approx(expected, rel=1e-6)


def test_default_is_buoyancy_assisted():
    # Same case as the turbulent air test: Nu = 98.24
    expected = 0.15 * (0.7 * 1e9 * f2(0.7)) ** (1.0 / 3.0)
    assert Nu_horizontal_plate_VDI(0.7, 1e9) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("Pr", [0.01, 0.7, 7.0, 1000.0])
def test_assisted_turbulent_prandtl_dependence(Pr):
    # Ra is fixed at 1e10, so Nu = 0.15*(1e10*f2(Pr))**(1/3), with f2 < 1
    expected = 0.15 * np.cbrt(1e10 * f2(Pr))
    result = Nu_horizontal_plate_VDI(Pr, 1e10 / Pr, buoyancy=True)
    assert result == pytest.approx(expected, rel=1e-6)


# LOOKS WRONG: the buoyancy=True example gives 203.897, I expect about 161.98, because 203.897 is reproduced by using exponent +20/11 in the Prandtl function f2 where VDI has -20/11.
# LOOKS WRONG: the documentation is said to state the implemented equation, but it gives no formula, constants or laminar/turbulent limit, so these expected values rest on my knowledge of the VDI correlations.
# LOOKS WRONG: the buoyancy enhanced cases are attributed to Stewartson (1958), but I expect the VDI Heat Atlas or its underlying correlation work, because Stewartson's paper is a laminar theoretical analysis and not a source for a turbulent correlation.
