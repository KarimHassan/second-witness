import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring cites the VDI Heat Atlas but does not print its correlations.
# These are the VDI (section F2) forms for horizontal plates, with Ra = Gr*Pr:
#   f1(Pr) = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#   f2(Pr) = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#   buoyancy assisted, Ra*f2 < 7e4:  Nu = 0.766*(Ra*f2)^(1/5)
#   buoyancy assisted, Ra*f2 > 7e4:  Nu = 0.15*(Ra*f2)^(1/3)
#   not assisted:                    Nu = 0.6*(Ra*f1)^(1/5)


def f1(Pr):
    return (1.0 + (0.492/Pr)**(9.0/16.0))**(-16.0/9.0)


def f2(Pr):
    return (1.0 + (0.322/Pr)**(11.0/20.0))**(-20.0/11.0)


def test_assisted_documented_inputs():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.70805; Ra*f2 = 1.25915e9
    # Nu = 0.15*(1.25915e9)^(1/3) = 0.15*1079.83 = 161.97
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)
    assert result == pytest.approx(161.97, rel=1e-4)


def test_unassisted_documented_example():
    # Ra = 1.77834e9; f1 = 0.66669; Ra*f1 = 1.18560e9
    # Nu = 0.6*(1.18560e9)^(1/5) = 0.6*65.281 = 39.1686
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False)
    assert result == pytest.approx(39.16864971535617, rel=1e-9)


def test_assisted_laminar_air():
    # Ra = 0.7*1e4 = 7000; f2 = 0.401259; Ra*f2 = 2808.8 (< 7e4)
    # Nu = 0.766*2808.8^(1/5) = 0.766*4.8944 = 3.749
    result = Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True)
    assert result == pytest.approx(3.749, rel=1e-3)
    assert result == pytest.approx(0.766*(0.7*1e4*f2(0.7))**0.2, rel=1e-10)


def test_assisted_turbulent_air():
    # Ra = 0.7*1e8 = 7e7; f2 = 0.401259; Ra*f2 = 2.8088e7 (> 7e4)
    # Nu = 0.15*(2.8088e7)^(1/3) = 0.15*303.98 = 45.60
    result = Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True)
    assert result == pytest.approx(45.60, rel=1e-3)
    assert result == pytest.approx(0.15*(0.7*1e8*f2(0.7))**(1.0/3.0), rel=1e-10)


def test_assisted_regime_is_selected_by_Ra_times_f2():
    # Ra = 8e4 (> 7e4), but Ra*f2 = 8e4*0.401259 = 32101 (< 7e4), so laminar
    # Nu = 0.766*32101^(1/5) = 0.766*7.967 = 6.103
    result = Nu_horizontal_plate_VDI(0.7, 8e4/0.7, buoyancy=True)
    assert result == pytest.approx(6.103, rel=1e-3)


def test_unassisted_air():
    # Ra = 7e7; f1 = 0.344836; Ra*f1 = 2.41385e7
    # Nu = 0.6*(2.41385e7)^(1/5) = 0.6*29.960 = 17.976
    result = Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=False)
    assert result == pytest.approx(17.976, rel=1e-3)
    assert result == pytest.approx(0.6*(0.7*1e8*f1(0.7))**0.2, rel=1e-10)


@pytest.mark.parametrize("Pr", [0.02, 0.7, 7.0, 1000.0])
def test_unassisted_prandtl_dependence(Pr):
    # Nu = 0.6*(Gr*Pr*f1(Pr))^(1/5) with Gr = 1e7
    result = Nu_horizontal_plate_VDI(Pr, 1e7, buoyancy=False)
    assert result == pytest.approx(0.6*(1e7*Pr*f1(Pr))**0.2, rel=1e-10)


@pytest.mark.parametrize("Pr", [0.02, 0.7, 7.0, 1000.0])
def test_assisted_turbulent_prandtl_dependence(Pr):
    # Gr = 1e10 gives Ra*f2 > 7e4 for each Pr
    # Nu = 0.15*(Gr*Pr*f2(Pr))^(1/3)
    result = Nu_horizontal_plate_VDI(Pr, 1e10, buoyancy=True)
    assert result == pytest.approx(0.15*(1e10*Pr*f2(Pr))**(1.0/3.0), rel=1e-10)


def test_default_is_buoyancy_assisted():
    # Signature default is buoyancy=True; same value as the laminar air case, 3.749
    assert Nu_horizontal_plate_VDI(0.7, 1e4) == pytest.approx(3.749, rel=1e-3)


# LOOKS WRONG: the buoyancy=True example gives 203.897, but VDI's 0.15*(Ra*f2)^(1/3) gives 161.97; 203.897 equals 0.15*(Ra/f2)^(1/3), so the Prandtl correction appears to be inverted.
# LOOKS WRONG: the buoyancy enhanced cases are attributed to Stewartson (1958), but that is a laminar boundary-layer analysis, so I would not expect it to be the source of a turbulent correlation or of the VDI forms.
# LOOKS WRONG: the documentation is described as stating its equation, but it gives no Nusselt correlation, constants, Prandtl functions, regime switch or validity range; these are needed to check the function against its source.
# WORDING: "recommened" should be "recommended".
# WORDING: "the equations there not quite the same" should be "the equations there are not quite the same".
