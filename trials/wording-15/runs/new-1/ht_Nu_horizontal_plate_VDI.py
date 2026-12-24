import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# VDI Heat Atlas correlations for a horizontal plate, with Ra = Gr*Pr:
#   hot surface facing up (buoyancy=True):
#       f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#       Nu = 0.766 (Ra f2)^(1/5)   for Ra f2 < 7e4
#       Nu = 0.15 (Ra f2)^(1/3)    for Ra f2 >= 7e4
#   hot surface facing down (buoyancy=False):
#       f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#       Nu = 0.6 (Ra f1)^(1/5)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_upper_turbulent_documented_inputs():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.7080; Ra f2 = 1.259e9
    # Nu = 0.15*(1.259e9)^(1/3) = 0.15*1079.8 = 161.98
    expected = 0.15 * (5.54 * 3.21e8 * f2(5.54)) ** (1.0 / 3.0)
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True) == pytest.approx(expected, rel=1e-8)


def test_lower_documented_inputs():
    # f1 = 0.6667; Ra f1 = 1.1856e9
    # Nu = 0.6*(1.1856e9)^(1/5) = 0.6*65.28 = 39.169
    expected = 0.6 * (5.54 * 3.21e8 * f1(5.54)) ** 0.2
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False) == pytest.approx(expected, rel=1e-8)
    assert expected == pytest.approx(39.16864971535617, rel=1e-10)


def test_upper_laminar_air():
    # Ra = 0.7*1e4 = 7000; f2 = 0.4013; Ra f2 = 2809
    # Nu = 0.766*2809^(1/5) = 0.766*4.894 = 3.749
    expected = 0.766 * (0.7 * 1e4 * f2(0.7)) ** 0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e4) == pytest.approx(expected, rel=1e-8)


def test_upper_turbulent_air():
    # Ra = 7e8; f2 = 0.4013; Ra f2 = 2.809e8
    # Nu = 0.15*(2.809e8)^(1/3) = 0.15*654.9 = 98.24
    expected = 0.15 * (0.7 * 1e9 * f2(0.7)) ** (1.0 / 3.0)
    assert Nu_horizontal_plate_VDI(0.7, 1e9) == pytest.approx(expected, rel=1e-8)


def test_lower_air():
    # Ra = 7e5; f1 = 0.3448; Ra f1 = 2.414e5
    # Nu = 0.6*(2.414e5)^(1/5) = 0.6*11.93 = 7.156
    expected = 0.6 * (0.7 * 1e6 * f1(0.7)) ** 0.2
    assert Nu_horizontal_plate_VDI(0.7, 1e6, buoyancy=False) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("Pr", [0.01, 0.7, 7.0, 1000.0])
def test_upper_just_below_transition(Pr):
    # Gr chosen so that Ra f2 = 5e4 < 7e4
    # Nu = 0.766*(5e4)^(1/5) = 0.766*8.706 = 6.669
    Gr = 5e4 / (Pr * f2(Pr))
    assert Nu_horizontal_plate_VDI(Pr, Gr) == pytest.approx(0.766 * 5e4 ** 0.2, rel=1e-8)


@pytest.mark.parametrize("Pr", [0.01, 0.7, 7.0, 1000.0])
def test_upper_just_above_transition(Pr):
    # Gr chosen so that Ra f2 = 1e5 > 7e4
    # Nu = 0.15*(1e5)^(1/3) = 0.15*46.416 = 6.962
    Gr = 1e5 / (Pr * f2(Pr))
    assert Nu_horizontal_plate_VDI(Pr, Gr) == pytest.approx(0.15 * 1e5 ** (1.0 / 3.0), rel=1e-8)


@pytest.mark.parametrize("Pr", [0.01, 0.7, 7.0, 1000.0])
def test_lower_prandtl_sweep(Pr):
    # Gr chosen so that Ra f1 = 1e5
    # Nu = 0.6*(1e5)^(1/5) = 0.6*10 = 6.0
    Gr = 1e5 / (Pr * f1(Pr))
    assert Nu_horizontal_plate_VDI(Pr, Gr, buoyancy=False) == pytest.approx(6.0, rel=1e-8)


def test_default_is_buoyancy_assisted():
    # Same case as the laminar air test: Nu = 3.749
    expected = 0.766 * (0.7 * 1e4 * f2(0.7)) ** 0.2
    result = Nu_horizontal_plate_VDI(0.7, 1e4)
    assert np.isclose(result, expected, rtol=1e-8, atol=0.0)


# LOOKS WRONG: the example gives Nu = 203.897 for Pr=5.54, Gr=3.21e8, buoyancy=True, I expect about 161.98, because VDI uses f2 = [1+(0.322/Pr)^(11/20)]^(-20/11) and 203.897 corresponds to an exponent of +20/11.

# WORDING: "recommened" should be "recommended".
# WORDING: "the equations there not quite the same" should be "the equations there are not quite the same".
