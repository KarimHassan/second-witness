import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring does not print the Nusselt equations. The expected values use
# the VDI Heat Atlas (section F2) correlations for horizontal plates, recalled
# from the cited source rather than read from a copy of it:
#   Ra = Gr*Pr
#   buoyancy-assisted:
#     f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#     Nu = 0.766*(Ra*f2)^(1/5)   for Ra*f2 < 7e4
#     Nu = 0.15*(Ra*f2)^(1/3)    for Ra*f2 >= 7e4
#   not assisted:
#     f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#     Nu = 0.6*(Ra*f1)^(1/5)


def f1(Pr):
    return (1.0 + (0.492/Pr)**(9.0/16.0))**(-16.0/9.0)


def f2(Pr):
    return (1.0 + (0.322/Pr)**(11.0/20.0))**(-20.0/11.0)


def test_assisted_turbulent_docstring_inputs():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.70804; Ra*f2 = 1.25913e9
    # Nu = 0.15*1079.8 = 161.97
    expected = 0.15*(3.21e8*5.54*f2(5.54))**(1.0/3.0)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_unassisted_docstring_inputs():
    # f1 = 0.66669; Ra*f1 = 1.18560e9; Nu = 0.6*65.281 = 39.169
    expected = 0.6*(3.21e8*5.54*f1(5.54))**0.2
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_assisted_laminar_air():
    # Ra = 7000; f2 = 0.40126; Ra*f2 = 2808.8; Nu = 0.766*4.8945 = 3.749
    expected = 0.766*(1e4*0.7*f2(0.7))**0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_assisted_turbulent_air():
    # Ra = 7e7; Ra*f2 = 2.8088e7; Nu = 0.15*303.97 = 45.60
    expected = 0.15*(1e8*0.7*f2(0.7))**(1.0/3.0)
    assert Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_unassisted_air_low_Ra():
    # Ra = 7000; f1 = 0.34484; Ra*f1 = 2413.9; Nu = 0.6*4.7483 = 2.849
    expected = 0.6*(1e4*0.7*f1(0.7))**0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_unassisted_air_high_Ra():
    # Ra*f1 = 2.4139e7; Nu = 0.6*29.960 = 17.98
    expected = 0.6*(1e8*0.7*f1(0.7))**0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_regime_uses_corrected_Rayleigh_number():
    # Ra = 1.05e5 > 7e4, but Ra*f2 = 42132 < 7e4, so laminar
    # Nu = 0.766*8.4125 = 6.444
    expected = 0.766*(1.5e5*0.7*f2(0.7))**0.2
    assert Nu_horizontal_plate_VDI(0.7, 1.5e5) == pytest.approx(expected, rel=1e-6)


def test_just_below_transition():
    # Choose Gr so that Ra*f2 = 6e4; Nu = 0.766*6e4^0.2 = 6.918
    Gr = 6e4/(0.7*f2(0.7))
    assert Nu_horizontal_plate_VDI(0.7, Gr) == pytest.approx(0.766*6e4**0.2, rel=1e-6)


def test_just_above_transition():
    # Choose Gr so that Ra*f2 = 8e4; Nu = 0.15*8e4^(1/3) = 6.463
    Gr = 8e4/(0.7*f2(0.7))
    assert Nu_horizontal_plate_VDI(0.7, Gr) == pytest.approx(0.15*8e4**(1.0/3.0), rel=1e-6)


def test_default_is_buoyancy_assisted():
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8) == pytest.approx(
        Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True), rel=1e-12)


# LOOKS WRONG: the example gives 203.897 for buoyancy=True, but I expect 161.97 from 0.15*(Ra*f2)^(1/3); 203.9 is what results if f2 uses exponent +20/11 instead of -20/11, which suggests a sign error in the code.
