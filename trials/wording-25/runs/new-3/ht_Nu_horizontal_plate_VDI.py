import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring prints no Nusselt equation. These are the VDI Heat Atlas
# (section F2, horizontal plates) correlations that it cites, with Ra = Gr*Pr:
#   Buoyancy assisted:
#     f2 = [1 + (0.322/Pr)^(11/20)]^(-20/11)
#     Nu = 0.766*(Ra*f2)^(1/5)   for Ra*f2 < 7e4
#     Nu = 0.15*(Ra*f2)^(1/3)    for Ra*f2 >= 7e4
#   Buoyancy opposed:
#     f1 = [1 + (0.492/Pr)^(9/16)]^(-16/9)
#     Nu = 0.6*(Ra*f1)^(1/5)


def f1(Pr):
    return (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


def f2(Pr):
    return (1.0 + (0.322 / Pr) ** (11.0 / 20.0)) ** (-20.0 / 11.0)


def test_assisted_turbulent_docstring_inputs():
    # Ra = 5.54*3.21e8 = 1.77834e9; f2 = 0.70804; Ra*f2 = 1.25913e9
    # Nu = 0.15*(1.25913e9)^(1/3) = 0.15*1079.8 = 161.97
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)
    assert result == pytest.approx(161.97, rel=1e-3)
    assert result == pytest.approx(0.15 * np.cbrt(5.54 * 3.21e8 * f2(5.54)), rel=1e-10)


def test_opposed_docstring_example():
    # f1 = 0.66668; Ra*f1 = 1.18558e9
    # Nu = 0.6*(1.18558e9)^(1/5) = 0.6*65.281 = 39.169
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False)
    assert result == pytest.approx(39.16864971535617, rel=1e-10)


def test_assisted_laminar_air():
    # Ra = 0.7*1e4 = 7000; f2 = 0.40126; Ra*f2 = 2808.8 (< 7e4)
    # Nu = 0.766*2808.8^(1/5) = 0.766*4.8945 = 3.749
    result = Nu_horizontal_plate_VDI(0.7, 1e4, buoyancy=True)
    assert result == pytest.approx(3.749, rel=1e-3)
    assert result == pytest.approx(0.766 * (0.7 * 1e4 * f2(0.7)) ** 0.2, rel=1e-10)


def test_assisted_turbulent_air():
    # Ra = 0.7*1e8 = 7e7; f2 = 0.40126; Ra*f2 = 2.8088e7 (> 7e4)
    # Nu = 0.15*(2.8088e7)^(1/3) = 0.15*303.97 = 45.60
    result = Nu_horizontal_plate_VDI(0.7, 1e8, buoyancy=True)
    assert result == pytest.approx(45.60, rel=1e-3)
    assert result == pytest.approx(0.15 * np.cbrt(0.7 * 1e8 * f2(0.7)), rel=1e-10)


@pytest.mark.parametrize("Pr, Gr", [(0.025, 1e8), (0.7, 1e6), (7.0, 1e7), (100.0, 1e5)])
def test_assisted_turbulent_prandtl_range(Pr, Gr):
    # Every case has Ra*f2 > 7e4, so Nu = 0.15*(Gr*Pr*f2)^(1/3)
    expected = 0.15 * np.cbrt(Gr * Pr * f2(Pr))
    assert Nu_horizontal_plate_VDI(Pr, Gr, buoyancy=True) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr, Gr", [(0.025, 1e5), (0.7, 1e4), (7.0, 1e3), (100.0, 1e2)])
def test_assisted_laminar_prandtl_range(Pr, Gr):
    # Every case has Ra*f2 < 7e4, so Nu = 0.766*(Gr*Pr*f2)^(1/5)
    expected = 0.766 * (Gr * Pr * f2(Pr)) ** 0.2
    assert Nu_horizontal_plate_VDI(Pr, Gr, buoyancy=True) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr, Gr", [(0.025, 1e7), (0.7, 1e4), (0.7, 1e8), (7.0, 1e6), (100.0, 1e5)])
def test_opposed_prandtl_range(Pr, Gr):
    # Nu = 0.6*(Gr*Pr*f1)^(1/5)
    expected = 0.6 * (Gr * Pr * f1(Pr)) ** 0.2
    assert Nu_horizontal_plate_VDI(Pr, Gr, buoyancy=False) == pytest.approx(expected, rel=1e-10)


def test_default_is_buoyancy_assisted():
    # The signature gives buoyancy=True as the default
    assert Nu_horizontal_plate_VDI(0.7, 1e4) == pytest.approx(
        0.766 * (0.7 * 1e4 * f2(0.7)) ** 0.2, rel=1e-10)


# LOOKS WRONG: the buoyancy=True example gives 203.897, but VDI gives 161.97; 203.897 equals 0.15*(Ra/f2)^(1/3), which suggests the f2 exponent is +20/11 instead of -20/11.
# LOOKS WRONG: the documentation is said to state the implemented equation, but it gives no Nu correlation, f1, f2 or laminar-turbulent limit; these are needed to verify the function.
# LOOKS WRONG: buoyancy=True is described as a "hot plate", but it should mean a hot surface facing up or a cold surface facing down, since orientation also decides whether buoyancy assists.

# WORDING: "recommened" should be "recommended".
# WORDING: "the equations there not quite the same" should be "the equations there are not quite the same".
