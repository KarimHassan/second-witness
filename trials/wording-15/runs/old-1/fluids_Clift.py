import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.12*(1 + 0.1935*28.2357) = 0.775634
    check(200.0, 0.7756342422322543)


@pytest.mark.parametrize("Re, expected", [
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    (0.001, 24000.1875),
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    (0.005, 4800.1875),
])
def test_below_0_01(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # w=-1, power=0.87: 240*(1 + 0.1315*0.1**0.87) = 240*1.017739 = 244.257
    (0.1, 24/0.1*(1 + 0.1315*0.1**0.87)),
    # w=0, power=0.82: 24*(1 + 0.1315) = 27.156
    (1.0, 27.156),
    # w=1, power=0.77: 2.4*(1 + 0.1315*5.888437) = 4.25839
    (10.0, 2.4*(1 + 0.1315*10**0.77)),
])
def test_range_0_01_to_20(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # 24/50 = 0.48, times (1 + 0.1935*50**0.6305)
    (50.0, 0.48*(1 + 0.1935*50**0.6305)),
    # 0.24*(1 + 0.1935*18.23896) = 1.087017
    (100.0, 0.24*(1 + 0.1935*100**0.6305)),
])
def test_range_20_to_260(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # w=2.69897: 1.6435 - 3.034182 + 1.134916 = -0.255766, 10**that = 0.5549
    (500.0, 10**(1.6435 - 1.1242*np.log10(500) + 0.1558*np.log10(500)**2)),
    # w=3: 1.6435 - 3.3726 + 1.4022 = -0.3269, 10**that = 0.4711
    (1000.0, 10**(-0.3269)),
])
def test_range_260_to_1500(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # w=3.69897: -2.4571 + 9.453628 - 12.717771 + 5.309063 = -0.41218, 10**that = 0.3871
    (5000.0, 10**(-2.4571 + 2.5558*np.log10(5000) - 0.9295*np.log10(5000)**2
                  + 0.1049*np.log10(5000)**3)),
    # w=4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923, 10**that = 0.4052
    (10000.0, 10**(-0.3923)),
])
def test_range_1500_to_12000(Re, expected):
    check(Re, expected)


def test_range_12000_to_44000():
    # w=4.30103: -1.9181 + 2.739756 - 1.176527 = -0.354871, 10**that = 0.4417
    w = np.log10(20000)
    check(20000.0, 10**(-1.9181 + 0.6370*w - 0.0636*w**2))


def test_range_44000_to_338000():
    # w=5: -4.3390 + 7.9045 - 3.8650 = -0.2995, 10**that = 0.5018
    check(100000.0, 10**(-0.2995))


@pytest.mark.parametrize("Re, expected", [
    # 29.78 - 5.3*5.544068 = 0.396439
    (350000.0, 29.78 - 5.3*np.log10(350000)),
    # 29.78 - 5.3*5.591065 = 0.147357
    (390000.0, 29.78 - 5.3*np.log10(390000)),
])
def test_range_338000_to_400000(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # 0.19*5.698970 - 0.49 = 0.592804 (as documented; see note below)
    (500000.0, 0.19*np.log10(500000) - 0.49),
    # 0.19*5.845098 - 0.49 = 0.620569 (as documented; see note below)
    (700000.0, 0.19*np.log10(700000) - 0.49),
])
def test_range_400000_to_1000000(Re, expected):
    check(Re, expected)


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 4e5 < Re < 1e6, I would expect 0.1*log10(Re) - 0.49 (Clift et al. as I recall it), since at Re=4e5 the stated form jumps from about 0.089 to 0.574; the tests for this range follow the documentation, so passing them does not show it is right.
# LOOKS WRONG: C_D = 24/Re + 3/16 for Re < 0.01, I would expect the Oseen form 24/Re*(1 + 3*Re/16) = 24/Re + 4.5, which nearly matches the next range at Re=0.01 (2404.5 vs about 2404.6, against 2400.19 as stated); the book's table may itself print 3/16, so check the source.
