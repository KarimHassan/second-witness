import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring prints no Nusselt equation. These are the VDI Heat Atlas (section F2)
# correlations for horizontal plates, as cited by the docstring, with Ra = Gr*Pr:
#   f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#   f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#   upper, laminar   (Ra*f2 < 7e4):  Nu = 0.766*(Ra*f2)^(1/5)
#   upper, turbulent (Ra*f2 > 7e4):  Nu = 0.15*(Ra*f2)^(1/3)
#   lower:                           Nu = 0.6*(Ra*f1)^(1/5)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_upper_turbulent_docstring_inputs():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.708039; Ra*f2 = 1.25913e9
    # Nu = 0.15*(1.25913e9)^(1/3) = 0.15*1079.80 = 161.97
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)
    assert result == pytest.approx(161.97, rel=1e-4)


def test_upper_turbulent_air():
    # Ra = 0.7*1e8 = 7e7; f2 = 0.401259; Ra*f2 = 2.80881e7
    # Nu = 0.15*(2.80881e7)^(1/3) = 0.15*303.98 = 45.597
    result = Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True)
    assert result == pytest.approx(45.597, rel=1e-4)


def test_upper_laminar_air():
    # Ra = 0.7*1e4 = 7000; f2 = 0.401259; Ra*f2 = 2808.81
    # Nu = 0.766*(2808.81)^(1/5) = 0.766*4.8945 = 3.7492
    result = Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True)
    assert result == pytest.approx(3.7492, rel=1e-4)


def test_upper_regime_uses_corrected_rayleigh():
    # Ra = 0.7*1.5e5 = 1.05e5 > 7e4, but Ra*f2 = 42132 < 7e4, so laminar
    # Nu = 0.766*(42132)^(1/5) = 0.766*8.4125 = 6.4439
    result = Nu_horizontal_plate_VDI(0.7, 1.5e5, buoyancy=True)
    assert result == pytest.approx(6.4439, rel=1e-4)


def test_lower_surface_docstring_inputs():
    # Ra = 1.77834e9; f1 = 0.666688; Ra*f1 = 1.18560e9
    # Nu = 0.6*(1.18560e9)^(1/5) = 0.6*65.281 = 39.169
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False)
    assert result == pytest.approx(39.16864971535617, rel=1e-9)


@pytest.mark.parametrize("Pr, Gr", [(0.7, 1e8), (5.54, 3.21e8), (100.0, 1e6)])
def test_upper_turbulent_equation(Pr, Gr):
    # Nu = 0.15*(Gr*Pr*f2)^(1/3); all three cases have Ra*f2 > 7e4
    expected = 0.15 * np.cbrt(Gr * Pr * f2(Pr))
    assert Nu_horizontal_plate_VDI(Pr, Gr, True) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Pr, Gr", [(0.7, 1e4), (5.54, 1e3), (100.0, 1e2)])
def test_upper_laminar_equation(Pr, Gr):
    # Nu = 0.766*(Gr*Pr*f2)^(1/5); all three cases have Ra*f2 < 7e4
    expected = 0.766 * (Gr * Pr * f2(Pr)) ** 0.2
    assert Nu_horizontal_plate_VDI(Pr, Gr, True) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("Pr, Gr", [(0.7, 1e5), (5.54, 1e4), (100.0, 1e6)])
def test_lower_surface_equation(Pr, Gr):
    # Nu = 0.6*(Gr*Pr*f1)^(1/5)
    expected = 0.6 * (Gr * Pr * f1(Pr)) ** 0.2
    assert Nu_horizontal_plate_VDI(Pr, Gr, False) == pytest.approx(expected, rel=1e-9)


def test_default_is_buoyancy_assisted():
    # Default buoyancy=True: same upper-surface value as above, 45.597
    assert Nu_horizontal_plate_VDI(0.7, 1e8) == pytest.approx(45.597, rel=1e-4)


# LOOKS WRONG: the example gives 203.897 for buoyancy=True, I expect 161.97 from VDI's 0.15*(Ra*f2)^(1/3), and 203.897 matches 0.15*(Ra/f2)^(1/3), which suggests the Prandtl correction is inverted.
# LOOKS WRONG: the buoyancy-enhanced cases are attributed to Stewartson (1958), I expect the VDI Heat Atlas to be their source, since Stewartson's paper is a laminar boundary-layer analysis rather than these correlations.
# LOOKS WRONG: the documentation is said to state the implemented equation, but it prints only the characteristic length, so the Nusselt correlations and limits used here come from my knowledge of VDI and should be checked against the Atlas.
