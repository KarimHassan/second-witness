import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# VDI Heat Atlas, section F2, free convection on horizontal plates, Ra = Gr*Pr
#
# Buoyancy assisted (hot surface facing up):
#   f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#   Nu = 0.766*(Ra*f2)^(1/5)   for Ra*f2 < 7e4
#   Nu = 0.15*(Ra*f2)^(1/3)    for Ra*f2 > 7e4
#
# Buoyancy opposed (hot surface facing down):
#   f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#   Nu = 0.6*(Ra*f1)^(1/5)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_assisted_turbulent_documented_inputs():
    # Ra = 3.21e8*5.54 = 1.77834e9; f2 = 0.70805; Ra*f2 = 1.25915e9 > 7e4
    # Nu = 0.15*(1.25915e9)^(1/3) = 0.15*1079.8 = 161.97
    expected = 0.15 * np.cbrt(3.21e8 * 5.54 * f2(5.54))
    assert expected == pytest.approx(161.97, rel=1e-3)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_opposed_documented_inputs():
    # Ra = 1.77834e9; f1 = 0.66668; Ra*f1 = 1.18558e9
    # Nu = 0.6*(1.18558e9)^(1/5) = 0.6*65.28 = 39.17
    expected = 0.6 * (3.21e8 * 5.54 * f1(5.54)) ** 0.2
    assert expected == pytest.approx(39.17, rel=1e-3)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_assisted_laminar_air():
    # Ra = 1e4*0.7 = 7000; f2 = 0.40126; Ra*f2 = 2808.8 < 7e4
    # Nu = 0.766*(2808.8)^(1/5) = 0.766*4.8945 = 3.749
    expected = 0.766 * (1e4 * 0.7 * f2(0.7)) ** 0.2
    assert expected == pytest.approx(3.749, rel=1e-3)
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_opposed_air():
    # Ra = 7000; f1 = 0.34484; Ra*f1 = 2413.9
    # Nu = 0.6*(2413.9)^(1/5) = 0.6*4.7484 = 2.849
    expected = 0.6 * (1e4 * 0.7 * f1(0.7)) ** 0.2
    assert expected == pytest.approx(2.849, rel=1e-3)
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_assisted_turbulent_air():
    # Ra = 1e8*0.7 = 7e7; f2 = 0.40126; Ra*f2 = 2.8088e7 > 7e4
    # Nu = 0.15*(2.8088e7)^(1/3) = 0.15*303.98 = 45.60
    expected = 0.15 * np.cbrt(1e8 * 0.7 * f2(0.7))
    assert expected == pytest.approx(45.60, rel=1e-3)
    assert Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_default_is_buoyancy_assisted():
    # Same case as the turbulent air test: Nu = 45.60
    expected = 0.15 * np.cbrt(1e8 * 0.7 * f2(0.7))
    assert Nu_horizontal_plate_VDI(0.7, 1e8) == pytest.approx(expected, rel=1e-6)


# LOOKS WRONG: the example gives Nu = 203.897 for buoyancy=True, but I expect 161.97 from 0.15*(Ra*f2)^(1/3); 203.897 is what results if f2 has exponent +20/11 instead of -20/11, which points to a sign error.
# LOOKS WRONG: the buoyancy-enhanced correlations are attributed to Stewartson (1958), but I understand that paper to be a theoretical laminar boundary-layer analysis, so I would not expect it to be the source of the VDI laminar and turbulent fits.
