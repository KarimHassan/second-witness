import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# VDI Heat Atlas correlations for horizontal plates, with Ra = Gr*Pr:
#   Buoyancy assisted:
#     f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#     Nu = 0.766*(Ra*f2)^(1/5)   for Ra*f2 < 7e4
#     Nu = 0.15*(Ra*f2)^(1/3)    for Ra*f2 >= 7e4
#   Buoyancy opposed:
#     f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#     Nu = 0.6*(Ra*f1)^(1/5)


def _f_assisted(Pr):
    return (1.0 + (0.322/Pr)**(11.0/20.0))**(-20.0/11.0)


def _f_opposed(Pr):
    return (1.0 + (0.492/Pr)**(9.0/16.0))**(-16.0/9.0)


def test_assisted_turbulent_documented_inputs():
    # Ra = 3.21e8*5.54 = 1.77834e9; f2 = 0.70805; Ra*f2 = 1.2592e9
    # Nu = 0.15*(1.2592e9)^(1/3) = 0.15*1079.8 = 161.98
    expected = 0.15*(3.21e8*5.54*_f_assisted(5.54))**(1.0/3.0)
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)
    assert result == pytest.approx(expected, rel=1e-8)


def test_opposed_documented_inputs():
    # Ra = 1.77834e9; f1 = 0.66669; Ra*f1 = 1.1856e9
    # Nu = 0.6*(1.1856e9)^(1/5) = 0.6*65.28 = 39.17
    expected = 0.6*(3.21e8*5.54*_f_opposed(5.54))**0.2
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False)
    assert result == pytest.approx(expected, rel=1e-8)


def test_assisted_laminar_air():
    # Ra = 1e4*0.7 = 7000; f2 = 0.40126; Ra*f2 = 2808.8 (< 7e4)
    # Nu = 0.766*2808.8^(1/5) = 0.766*4.8945 = 3.749
    expected = 0.766*(1e4*0.7*_f_assisted(0.7))**0.2
    result = Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True)
    assert result == pytest.approx(expected, rel=1e-8)


def test_assisted_turbulent_air():
    # Ra = 1e9*0.7 = 7e8; f2 = 0.40126; Ra*f2 = 2.8088e8 (> 7e4)
    # Nu = 0.15*(2.8088e8)^(1/3) = 0.15*654.9 = 98.23
    expected = 0.15*(1e9*0.7*_f_assisted(0.7))**(1.0/3.0)
    result = Nu_horizontal_plate_VDI(0.7, 1e9, buoyancy=True)
    assert result == pytest.approx(expected, rel=1e-8)


def test_opposed_air():
    # Ra = 1e6*0.7 = 7e5; f1 = 0.34484; Ra*f1 = 2.4139e5
    # Nu = 0.6*(2.4139e5)^(1/5) = 0.6*11.927 = 7.156
    expected = 0.6*(1e6*0.7*_f_opposed(0.7))**0.2
    result = Nu_horizontal_plate_VDI(0.7, 1e6, buoyancy=False)
    assert result == pytest.approx(expected, rel=1e-8)


def test_default_is_buoyancy_assisted():
    # Same case as the laminar air test: Nu = 0.766*2808.8^(1/5) = 3.749
    expected = 0.766*(1e4*0.7*_f_assisted(0.7))**0.2
    result = Nu_horizontal_plate_VDI(0.7, 1e4)
    assert np.isclose(result, expected, rtol=1e-8, atol=0.0)


# LOOKS WRONG: the example gives 203.897 for Pr=5.54, Gr=3.21e8, buoyancy=True, I would expect about 161.98 from 0.15*(Ra*f2)^(1/3); 203.897 matches 0.15*(Ra/f2)^(1/3), which suggests the sign of the f2 exponent is flipped.
# LOOKS WRONG: the buoyancy-enhanced correlations are attributed to Stewartson (1958), I would expect the VDI Heat Atlas sources for these fits, since Stewartson's paper is a theoretical laminar boundary-layer analysis that does not cover the turbulent correlation.
