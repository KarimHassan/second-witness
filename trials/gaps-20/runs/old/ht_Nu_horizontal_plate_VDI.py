import numpy as np
import pytest

from ht.conv_free_immersed import Nu_horizontal_plate_VDI

# The documentation gives no Nusselt equations. The values here use the VDI Heat Atlas
# correlations for horizontal plates, with Ra = Gr*Pr:
#   not assisted:       Nu = 0.6*(Ra*f1)**(1/5),  f1 = [1 + (0.492/Pr)**(9/16)]**(-16/9)
#   assisted laminar:   Nu = 0.766*(Ra*f2)**(1/5)
#   assisted turbulent: Nu = 0.15*(Ra*f2)**(1/3), f2 as in the first NOT SETTLED line


def test_not_assisted_documented_example():
    # Ra = 5.54*3.21e8 = 1.77834e9; f1 = 0.66668; Ra*f1 = 1.18559e9
    # 0.6*(1.18559e9)**0.2 = 0.6*65.28 = 39.17
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=False) == pytest.approx(
        39.16864971535617, rel=1e-9)


@pytest.mark.parametrize("Ra", [1e4, 1e6, 1e9])
def test_not_assisted_at_pr_0_492(Ra):
    # Pr = 0.492 gives f1 = 2**(-16/9)
    # Nu = 0.6*(Ra*2**(-16/9))**0.2; at Ra = 1e6 this is 7.432
    expected = 0.6 * (Ra * 2.0 ** (-16.0 / 9.0)) ** 0.2
    result = Nu_horizontal_plate_VDI(0.492, Ra / 0.492, buoyancy=False)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr", [0.01, 0.7, 7.0, 1000.0])
def test_not_assisted_prandtl_dependence(Pr):
    # Ra = 1e7 fixed; Nu = 0.6*(1e7 * f1(Pr))**0.2
    f1 = (1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)
    expected = 0.6 * (1e7 * f1) ** 0.2
    result = Nu_horizontal_plate_VDI(Pr, 1e7 / Pr, buoyancy=False)
    assert result == pytest.approx(expected, rel=1e-10)


def test_assisted_turbulent_large_pr_limit():
    # Pr = 1e12 makes f2 -> 1 (within about 3e-7); Ra = 1e12*1e-3 = 1e9
    # Nu = 0.15*(1e9)**(1/3) = 0.15*1000 = 150
    assert Nu_horizontal_plate_VDI(1e12, 1e-3, buoyancy=True) == pytest.approx(150.0, rel=1e-5)


def test_assisted_laminar_large_pr_limit():
    # Pr = 1e12 makes f2 -> 1; Ra = 1e12*1e-8 = 1e4
    # Nu = 0.766*(1e4)**0.2 = 0.766*6.309573 = 4.833133
    assert Nu_horizontal_plate_VDI(1e12, 1e-8, buoyancy=True) == pytest.approx(4.833133, rel=1e-5)


def test_assisted_turbulent_grashof_scaling():
    # Nu ~ Gr**(1/3), so 8 times Gr doubles Nu
    low = Nu_horizontal_plate_VDI(0.7, 1e9)
    high = Nu_horizontal_plate_VDI(0.7, 8e9)
    assert high / low == pytest.approx(2.0, rel=1e-10)


def test_assisted_laminar_grashof_scaling():
    # Nu ~ Gr**(1/5), so 32 times Gr doubles Nu
    low = Nu_horizontal_plate_VDI(0.7, 10.0)
    high = Nu_horizontal_plate_VDI(0.7, 320.0)
    assert high / low == pytest.approx(2.0, rel=1e-10)


def test_default_is_buoyancy_assisted():
    # The signature documents buoyancy=True as the default
    assert Nu_horizontal_plate_VDI(5.54, 3.21e8) == Nu_horizontal_plate_VDI(5.54, 3.21e8, buoyancy=True)

# NOT SETTLED: The assisted example (203.897) matches 0.15*(Ra*f2)**(1/3) only with f2 = [1+(0.322/Pr)**(11/20)]**(+20/11). I expect the VDI exponent -20/11, which gives about 161.97, so is the example and the code behind it wrong?
# NOT SETTLED: No Nusselt equations or laminar-turbulent switch point are documented. I expect the switch at Ra*f2 = 7e4 (not at Ra = 7e4), so which criterion is intended?
