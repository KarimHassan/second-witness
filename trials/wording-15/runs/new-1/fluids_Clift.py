import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.12*(1 + 5.4636) = 0.775634
    check(200, 0.7756342422322543)


@pytest.mark.parametrize("Re", [0.001, 0.005])
def test_below_0_01(Re):
    # As documented (see LOOKS WRONG below):
    # Re=0.001: 24000 + 0.1875 = 24000.1875
    # Re=0.005: 4800 + 0.1875 = 4800.1875
    check(Re, 24.0 / Re + 3.0 / 16.0)


@pytest.mark.parametrize("Re, exponent", [
    # log10(0.1) = -1, exponent = 0.87, C_D = 240*(1 + 0.1315*0.134896) = 244.257
    (0.1, 0.87),
    # log10(1) = 0, exponent = 0.82, C_D = 24*1.1315 = 27.156
    (1.0, 0.82),
    # log10(10) = 1, exponent = 0.77, C_D = 2.4*(1 + 0.1315*5.88844) = 4.25839
    (10.0, 0.77),
])
def test_0_01_to_20(Re, exponent):
    check(Re, 24.0 / Re * (1.0 + 0.1315 * Re**exponent))


def test_20_to_260():
    # 24/100*(1 + 0.1935*100**0.6305) = 0.24*(1 + 3.52925) = 1.08702
    check(100.0, 0.24 * (1.0 + 0.1935 * 100.0**0.6305))


def test_260_to_1500():
    # w = 3: 1.6435 - 3.3726 + 1.4022 = -0.3269, C_D = 0.47108
    check(1000.0, 10.0**-0.3269)


def test_1500_to_12000():
    # w = log10(5000) = 3.698970
    # -2.4571 + 9.453828 - 12.717771 + 5.309063 = -0.411980, C_D = 0.3873
    w = np.log10(5000.0)
    check(5000.0, 10.0**(-2.4571 + 2.5558*w - 0.9295*w**2 + 0.1049*w**3))


def test_12000_to_44000():
    # w = log10(20000) = 4.301030
    # -1.9181 + 2.739756 - 1.176527 = -0.354871, C_D = 0.4417
    w = np.log10(20000.0)
    check(20000.0, 10.0**(-1.9181 + 0.6370*w - 0.0636*w**2))


def test_44000_to_338000():
    # w = 5: -4.3390 + 7.9045 - 3.8650 = -0.2995, C_D = 0.50177
    check(1e5, 10.0**-0.2995)


def test_338000_to_400000():
    # w = log10(360000) = 5.556303
    # 29.78 - 29.448404 = 0.331596
    check(360000.0, 29.78 - 5.3*np.log10(360000.0))


@pytest.mark.parametrize("Re", [500000.0, 800000.0])
def test_400000_to_1000000(Re):
    # As documented (see LOOKS WRONG below):
    # Re=5e5: 0.19*5.698970 - 0.49 = 0.592804
    # Re=8e5: 0.19*5.903090 - 0.49 = 0.631587
    check(Re, 0.19*np.log10(Re) - 0.49)


# LOOKS WRONG: for 400000 < Re < 1000000 the docstring states C_D = 0.19*log10(Re) - 0.49, but I would expect 0.1*log10(Re) - 0.49, because the stated form jumps from about 0.089 to 0.574 at Re = 400000, while 0.1 gives about 0.070 there.
# LOOKS WRONG: for Re < 0.01 the docstring states C_D = 24/Re + 3/16, but I would expect 24/Re*(1 + 3*Re/16) = 24/Re + 4.5, because that is the Oseen correction and it meets the next range at Re = 0.01 (about 2404.5, versus 2400.19 as stated).
