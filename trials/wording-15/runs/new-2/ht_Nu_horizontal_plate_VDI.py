import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring names the VDI Heat Atlas correlations but does not print them.
# These are the VDI Heat Atlas (2010) forms for a horizontal plate, Ra = Gr*Pr:
#   assisted, Ra*f2 < 7e4:   Nu = 0.766*(Ra*f2)**(1/5)
#   assisted, Ra*f2 >= 7e4:  Nu = 0.15*(Ra*f2)**(1/3)
#   not assisted:            Nu = 0.6*(Ra*f1)**(1/5)
#   f1 = (1 + (0.492/Pr)**(9/16))**(-16/9)
#   f2 = (1 + (0.322/Pr)**(11/20))**(-20/11)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_assisted_laminar_air():
    # f2 = 0.40125; Ra*f2 = 7000*0.40125 = 2808.8 (< 7e4)
    # Nu = 0.766*2808.8**0.2 = 0.766*4.8944 = 3.749
    assert Nu_horizontal_plate_VDI(0.7, 1e4, True) == pytest.approx(3.749, rel=1e-3)


def test_assisted_turbulent_air():
    # Ra*f2 = 7e7*0.40125 = 2.8088e7 (> 7e4)
    # Nu = 0.15*2.8088e7**(1/3) = 0.15*303.97 = 45.60
    assert Nu_horizontal_plate_VDI(0.7, 1e8, True) == pytest.approx(45.60, rel=1e-3)


def test_assisted_turbulent_water_docstring_inputs():
    # f2 = 0.70804; Ra*f2 = 1.77834e9*0.70804 = 1.25913e9
    # Nu = 0.15*1.25913e9**(1/3) = 0.15*1079.8 = 161.97
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, True) == pytest.approx(161.97, rel=1e-3)


def test_not_assisted_air():
    # f1 = 0.34484; Ra*f1 = 7e5*0.34484 = 2.4139e5
    # Nu = 0.6*2.4139e5**0.2 = 0.6*11.927 = 7.156
    assert Nu_horizontal_plate_VDI(0.7, 1e6, False) == pytest.approx(7.156, rel=1e-3)


def test_not_assisted_water_docstring_inputs():
    # f1 = 0.66670; Ra*f1 = 1.77834e9*0.66670 = 1.18561e9
    # Nu = 0.6*1.18561e9**0.2 = 0.6*65.28 = 39.17
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, False) == pytest.approx(39.17, rel=1e-3)


@pytest.mark.parametrize("Pr, Gr", [(0.02, 1e5), (0.7, 5e4), (7.0, 1e3), (100.0, 1e1)])
def test_assisted_laminar_range(Pr, Gr):
    x = Gr * Pr * f2(Pr)  # all points are below 7e4
    assert x < 7e4
    expected = 0.766 * x ** 0.2
    assert Nu_horizontal_plate_VDI(Pr, Gr, True) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Pr, Gr", [(0.02, 1e9), (0.7, 1e6), (7.0, 1e7), (100.0, 1e8)])
def test_assisted_turbulent_range(Pr, Gr):
    x = Gr * Pr * f2(Pr)  # all points are above 7e4
    assert x > 7e4
    expected = 0.15 * np.cbrt(x)
    assert Nu_horizontal_plate_VDI(Pr, Gr, True) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Pr, Gr", [(0.02, 1e7), (0.7, 1e5), (7.0, 1e6), (100.0, 1e6)])
def test_not_assisted_range(Pr, Gr):
    expected = 0.6 * (Gr * Pr * f1(Pr)) ** 0.2
    assert Nu_horizontal_plate_VDI(Pr, Gr, False) == pytest.approx(expected, rel=1e-9)


def test_default_is_buoyancy_assisted():
    # Same point as test_assisted_turbulent_air: Nu = 45.60
    assert Nu_horizontal_plate_VDI(0.7, 1e8) == pytest.approx(45.60, rel=1e-3)


# LOOKS WRONG: the example gives 203.897 for buoyancy=True, but VDI gives 161.97; 203.897 is reproduced by using exponent +20/11 in f2 instead of -20/11, so the code behind the example likely has this sign error.
# LOOKS WRONG: buoyancy=True is described as the "hot plate" case, but it should mean a hot surface facing up or a cold surface facing down, since a cold plate's lower face is also buoyancy assisted and would otherwise be given False.
# WORDING: "recommened" should be "recommended".
# WORDING: "the equations there not quite the same" should be "the equations there are not quite the same".
