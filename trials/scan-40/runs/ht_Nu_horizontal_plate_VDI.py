import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The docstring does not print the Nusselt equations. The lower-surface form used
# here is recalled from the VDI Heat Atlas, not checked against a copy:
#   Nu = 0.6*(Ra*f1)**(1/5), Ra = Gr*Pr
#   f1 = (1 + (0.492/Pr)**(9/16))**(-16/9)
# It reproduces the documented buoyancy=False example.


def test_lower_surface_documented_example():
    # Ra = 3.21e8*5.54 = 1.77834e9; f1 = 0.66668; Ra*f1 = 1.18558e9
    # 0.6*(1.18558e9)**0.2 = 39.1686
    result = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False)
    assert result == pytest.approx(39.16864971535617, rel=1e-10)


@pytest.mark.parametrize("Pr, Gr, expected", [
    # f1 = 2**(-16/9); Ra = 4.92e5; Nu ~ 6.449
    (0.492, 1e6, 0.6 * (4.92e5 * 2.0 ** (-16.0 / 9.0)) ** 0.2),
    # f1 = (1 + (0.492/0.7)**(9/16))**(-16/9) ~ 0.3448; Ra = 7e6; Nu ~ 11.34
    (0.7, 1e7, 0.6 * (7e6 * (1 + (0.492 / 0.7) ** 0.5625) ** (-16.0 / 9.0)) ** 0.2),
    # f1 = (1 + 0.00492**(9/16))**(-16/9) ~ 0.9164; Ra = 1e7; Nu ~ 14.81
    (100.0, 1e5, 0.6 * (1e7 * (1 + 0.00492 ** 0.5625) ** (-16.0 / 9.0)) ** 0.2),
])
def test_lower_surface_values(Pr, Gr, expected):
    result = Nu_horizontal_plate_VDI(Pr, Gr, buoyancy=False)
    assert result == pytest.approx(expected, rel=1e-10)


def test_lower_surface_grashof_scaling():
    # Nu ~ Gr**(1/5), so Gr*32 gives Nu*32**(1/5) = Nu*2
    low = Nu_horizontal_plate_VDI(0.7, 1e5, buoyancy=False)
    high = Nu_horizontal_plate_VDI(0.7, 3.2e6, buoyancy=False)
    assert high / low == pytest.approx(2.0, rel=1e-10)


def test_upper_surface_laminar_grashof_scaling():
    # Laminar Nu ~ Gr**(1/5), so Gr*32 gives Nu*2
    low = Nu_horizontal_plate_VDI(0.7, 1e2, buoyancy=True)
    high = Nu_horizontal_plate_VDI(0.7, 3.2e3, buoyancy=True)
    assert high / low == pytest.approx(2.0, rel=1e-10)


def test_upper_surface_turbulent_grashof_scaling():
    # Turbulent Nu ~ Gr**(1/3), so Gr*8 gives Nu*8**(1/3) = Nu*2
    low = Nu_horizontal_plate_VDI(5.54, 1e9, buoyancy=True)
    high = Nu_horizontal_plate_VDI(5.54, 8e9, buoyancy=True)
    assert high / low == pytest.approx(2.0, rel=1e-10)


def test_buoyancy_defaults_to_true():
    # Omitting the argument must match buoyancy=True, per the signature
    default = Nu_horizontal_plate_VDI(5.54, 3.21e8)
    explicit = Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)
    assert np.isclose(default, explicit, rtol=1e-12, atol=0.0)

# NOT SETTLED: The upper-surface example 203.897 matches 0.15*(Ra*f2)**(1/3) only with f2 = (1+(0.322/Pr)**(11/20))**(+20/11); I recall VDI using exponent -20/11, giving about 162 instead. Is the positive exponent a sign error?
# NOT SETTLED: The docstring states no Nusselt equation, so can the author supply and verify against VDI the constants and exponents (0.6, 0.492, 9/16; 0.766, 0.15, 0.322, 11/20) that these tests and any upper-surface value rely on?
# NOT SETTLED: The laminar-turbulent transition for the upper surface is not documented; I recall Ra*f2 = 7e4, so what is the threshold, on which variable, and which branch applies at equality?
