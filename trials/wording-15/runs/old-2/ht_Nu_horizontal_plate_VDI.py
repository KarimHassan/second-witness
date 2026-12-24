import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring gives no Nusselt equation, so these are the VDI Heat Atlas
# horizontal-plate correlations, with Ra = Gr*Pr.
#
# Buoyancy-assisted:
#   f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#   Nu = 0.766*(Ra*f2)^(1/5)   for Ra*f2 < 7e4   (laminar)
#   Nu = 0.15*(Ra*f2)^(1/3)    for Ra*f2 > 7e4   (turbulent)
#
# Buoyancy-hindered:
#   f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#   Nu = 0.6*(Ra*f1)^(1/5)


def _f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def _f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def test_assisted_turbulent_water():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.708038; Ra*f2 = 1.25913e9
    # Nu = 0.15*1079.84 = 161.98
    expected = 0.15 * np.cbrt(5.54 * 3.21e8 * _f2(5.54))
    assert expected == pytest.approx(161.98, rel=1e-4)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_assisted_turbulent_air():
    # Ra = 0.7*1e8 = 7e7; f2 = 0.401259; Ra*f2 = 2.80881e7
    # Nu = 0.15*303.96 = 45.594
    expected = 0.15 * np.cbrt(0.7 * 1e8 * _f2(0.7))
    assert expected == pytest.approx(45.594, rel=1e-4)
    assert Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_assisted_laminar_air():
    # Ra = 0.7*1e4 = 7000; f2 = 0.401259; Ra*f2 = 2808.8 (< 7e4)
    # Nu = 0.766*4.8943 = 3.7490
    expected = 0.766 * (0.7 * 1e4 * _f2(0.7)) ** 0.2
    assert expected == pytest.approx(3.7490, rel=1e-4)
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True) == pytest.approx(expected, rel=1e-6)


def test_hindered_water_documented_example():
    # Ra = 1.77834e9; f1 = 0.666689; Ra*f1 = 1.18560e9
    # Nu = 0.6*65.281 = 39.169, which agrees with the docstring example
    expected = 0.6 * (5.54 * 3.21e8 * _f1(5.54)) ** 0.2
    assert expected == pytest.approx(39.16864971535617, rel=1e-6)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_hindered_air():
    # Ra = 7000; f1 = 0.344836; Ra*f1 = 2413.85
    # Nu = 0.6*4.7483 = 2.8490
    expected = 0.6 * (0.7 * 1e4 * _f1(0.7)) ** 0.2
    assert expected == pytest.approx(2.8490, rel=1e-4)
    assert Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=False) == pytest.approx(expected, rel=1e-6)


def test_default_is_buoyancy_assisted():
    # Same case as the turbulent air test: Nu = 45.594
    expected = 0.15 * np.cbrt(0.7 * 1e8 * _f2(0.7))
    assert Nu_horizontal_plate_VDI(0.7, 1e8) == pytest.approx(expected, rel=1e-6)


# LOOKS WRONG: the example gives Nu = 203.897 for buoyancy=True, but I expect 161.98; 203.897 is reproduced by using exponent +20/11 in f2 instead of -20/11, which points to a sign error in the Prandtl correction.
# LOOKS WRONG: the buoyancy-enhanced correlations are attributed to Stewartson (1958), but I understand that paper to be a laminar boundary-layer analysis, so it would not be the source of the turbulent equation or the VDI Prandtl correction.
# LOOKS WRONG: the documentation is said to state the implemented equation, but it gives no Nusselt equation, coefficients or laminar-turbulent limit; these should be written out so the code can be checked against them.
