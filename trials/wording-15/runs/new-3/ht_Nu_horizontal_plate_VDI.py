# NOTE: the docstring prints no Nusselt equations, constants or laminar/turbulent limit.
# The correlations below are the VDI Heat Atlas forms as I recall them, not checked
# against the book here. Ra = Gr*Pr, and:
#   upper (buoyancy=True):  f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#                           Nu = 0.766*(Ra*f2)^(1/5)  if Ra*f2 < 7e4
#                           Nu = 0.15*(Ra*f2)^(1/3)   otherwise
#   lower (buoyancy=False): f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#                           Nu = 0.6*(Ra*f1)^(1/5)
import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI


def test_upper_turbulent_water_like():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.70803; Ra*f2 = 1.25912e9
    # Nu = 0.15*(1.25912e9)^(1/3) = 0.15*1079.8 = 161.97
    Nu = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)
    assert Nu == pytest.approx(161.97, rel=1e-3)


def test_upper_turbulent_air_like():
    # Ra = 0.7*1e8 = 7e7; f2 = 0.401259; Ra*f2 = 2.80881e7
    # Nu = 0.15*(2.80881e7)^(1/3) = 0.15*303.97 = 45.60
    Nu = Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True)
    assert Nu == pytest.approx(45.60, rel=1e-3)


def test_upper_laminar_air_like():
    # Ra = 0.7*1e4 = 7000; f2 = 0.401259; Ra*f2 = 2808.8 (< 7e4)
    # Nu = 0.766*(2808.8)^(1/5) = 0.766*4.8945 = 3.749
    Nu = Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True)
    assert Nu == pytest.approx(3.749, rel=1e-3)


def test_lower_water_like():
    # Ra = 1.77834e9; f1 = 0.66669; Ra*f1 = 1.18558e9
    # Nu = 0.6*(1.18558e9)^(1/5) = 0.6*65.28 = 39.17
    Nu = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False)
    assert Nu == pytest.approx(39.17, rel=1e-3)


def test_lower_air_like():
    # Ra = 7e7; f1 = 0.344836; Ra*f1 = 2.41385e7
    # Nu = 0.6*(2.41385e7)^(1/5) = 0.6*29.960 = 17.976
    Nu = Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=False)
    assert Nu == pytest.approx(17.976, rel=1e-3)


@pytest.mark.parametrize("Pr, Gr", [(0.7, 1e4), (0.7, 1e8), (5.54, 3.21e8), (100.0, 1e6)])
def test_default_is_buoyancy_assisted(Pr, Gr):
    # The signature gives buoyancy=True as the default
    assert Nu_horizontal_plate_VDI(Pr, Gr) == pytest.approx(
        Nu_horizontal_plate_VDI(Pr, Gr, buoyancy=True), rel=1e-12)


@pytest.mark.parametrize("Pr", [0.01, 0.7, 7.0, 1000.0])
def test_upper_turbulent_prandtl_dependence(Pr):
    # Ra is held at 1e9, so Ra*f2 is well above 7e4 for these Pr
    Ra = 1e9
    f2 = (1.0 + (0.322/Pr)**(11.0/20.0))**(-20.0/11.0)
    expected = 0.15*np.cbrt(Ra*f2)
    assert Nu_horizontal_plate_VDI(Pr, Ra/Pr, True) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Pr", [0.01, 0.7, 7.0, 1000.0])
def test_lower_prandtl_dependence(Pr):
    Ra = 1e7
    f1 = (1.0 + (0.492/Pr)**(9.0/16.0))**(-16.0/9.0)
    expected = 0.6*(Ra*f1)**0.2
    assert Nu_horizontal_plate_VDI(Pr, Ra/Pr, False) == pytest.approx(expected, rel=1e-9)


# LOOKS WRONG: the example gives 203.897 for buoyancy=True, I expect about 161.97; 203.897 matches 0.15*(Ra/f2)^(1/3), which suggests the Prandtl correction is inverted (exponent +20/11 instead of -20/11).

# NOT SETTLED: the sign of Gr for a cooled plate (buoyancy=False), where plate minus fluid temperature is negative; should Gr always be passed as a positive magnitude?

# WORDING: "recommened" should be "recommended".
# WORDING: "the equations there not quite the same" should be "the equations there are not quite the same".
