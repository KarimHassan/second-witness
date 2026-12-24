import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring gives no Nusselt equations. These are the VDI Heat Atlas (F2)
# horizontal-plate correlations that it cites, with Ra = Gr*Pr:
#   buoyancy-assisted:
#       f2 = [1 + (0.322/Pr)**(11/20)]**(-20/11)
#       Nu = 0.766*(Ra*f2)**(1/5)   for Ra*f2 < 7e4
#       Nu = 0.15*(Ra*f2)**(1/3)    for Ra*f2 >= 7e4
#   not assisted:
#       f1 = [1 + (0.492/Pr)**(9/16)]**(-16/9)
#       Nu = 0.6*(Ra*f1)**(1/5)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_assisted_laminar_air():
    # f2(0.7) = 0.40126; Ra*f2 = 7000*0.40126 = 2808.8 (< 7e4)
    # Nu = 0.766*2808.8**0.2 = 0.766*4.894 = 3.749
    expected = 0.766 * (1e4 * 0.7 * f2(0.7)) ** 0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_assisted_turbulent_air():
    # Ra*f2 = 7e7*0.40126 = 2.8088e7 (> 7e4)
    # Nu = 0.15*2.8088e7**(1/3) = 0.15*303.97 = 45.60
    expected = 0.15 * (1e8 * 0.7 * f2(0.7)) ** (1.0 / 3.0)
    assert Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_assisted_turbulent_docstring_inputs():
    # f2(5.54) = 0.70804; Ra*f2 = 1.77834e9*0.70804 = 1.25913e9
    # Nu = 0.15*1.25913e9**(1/3) = 0.15*1079.8 = 161.97
    expected = 0.15 * (3.21e8 * 5.54 * f2(5.54)) ** (1.0 / 3.0)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_assisted_regime_uses_ra_times_f2():
    # Ra = 1.05e5 (> 7e4), but Ra*f2 = 4.2132e4 (< 7e4), so laminar
    # Nu = 0.766*4.2132e4**0.2 = 0.766*8.412 = 6.444
    expected = 0.766 * (1.5e5 * 0.7 * f2(0.7)) ** 0.2
    assert Nu_horizontal_plate_VDI(0.7, 1.5e5, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_unassisted_air():
    # f1(0.7) = 0.34484; Ra*f1 = 7e5*0.34484 = 2.4139e5
    # Nu = 0.6*2.4139e5**0.2 = 0.6*11.927 = 7.156
    expected = 0.6 * (1e6 * 0.7 * f1(0.7)) ** 0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e6, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_unassisted_docstring_example():
    # f1(5.54) = 0.66669; Ra*f1 = 1.77834e9*0.66669 = 1.18560e9
    # Nu = 0.6*1.18560e9**0.2 = 0.6*65.28 = 39.17
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False) == pytest.approx(39.16864971535617, rel=1e-6)


def test_default_is_buoyancy_assisted():
    # same case as test_assisted_turbulent_air: Nu = 45.60
    expected = 0.15 * (1e8 * 0.7 * f2(0.7)) ** (1.0 / 3.0)
    assert Nu_horizontal_plate_VDI(0.7, 1e8) == pytest.approx(expected, rel=1e-6)


# LOOKS WRONG: the example gives 203.897 for buoyancy=True, I would expect 161.97, because 203.9 is what results if f2 uses the exponent +20/11 instead of -20/11.
# LOOKS WRONG: Stewartson (1958) is cited as the source of the buoyancy-enhanced cases, I would expect VDI or an experimental correlation source, because that paper is a laminar boundary-layer analysis and does not give these f2-based laminar and turbulent correlations.
