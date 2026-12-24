import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.12*(1 + 5.4636) = 0.77563
    check(200, 0.7756342422322543)


@pytest.mark.parametrize("Re, expected", [
    (0.001, 24000.1875),  # 24/0.001 + 3/16 = 24000 + 0.1875
    (0.005, 4800.1875),   # 24/0.005 + 3/16 = 4800 + 0.1875
])
def test_below_0p01(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # log10=-1, exponent 0.87: 240*(1 + 0.1315*0.1**0.87), about 244.26
    (0.1, 240*(1 + 0.1315*10**-0.87)),
    # log10=0, exponent 0.82: 24*(1 + 0.1315) = 27.156
    (1.0, 27.156),
    # log10=1, exponent 0.77: 2.4*(1 + 0.1315*10**0.77), about 4.2584
    (10.0, 2.4*(1 + 0.1315*10**0.77)),
])
def test_0p01_to_20(Re, expected):
    check(Re, expected)


def test_20_to_260():
    # 100**0.6305 = 10**1.261; 0.24*(1 + 0.1935*10**1.261), about 1.0870
    check(100.0, 0.24*(1 + 0.1935*10**1.261))


def test_260_to_1500():
    # log10=3: 1.6435 - 1.1242*3 + 0.1558*9 = -0.3269; 10**-0.3269, about 0.4711
    check(1000.0, 10**-0.3269)


def test_1500_to_12000():
    # log10=4: -2.4571 + 2.5558*4 - 0.9295*16 + 0.1049*64 = -0.3923
    check(1e4, 10**-0.3923)


def test_12000_to_44000():
    # log10=4.5: -1.9181 + 0.6370*4.5 - 0.0636*20.25 = -0.3395
    check(10**4.5, 10**-0.3395)


def test_44000_to_338000():
    # log10=5: -4.3390 + 1.5809*5 - 0.1546*25 = -0.2995
    check(1e5, 10**-0.2995)


def test_338000_to_400000():
    # 29.78 - 5.3*log10(350000) = 29.78 - 5.3*5.544068, about 0.39644
    check(350000.0, 29.78 - 5.3*np.log10(350000.0))


@pytest.mark.parametrize("Re, expected", [
    # 0.19*5.698970 - 0.49, about 0.59280 (documented coefficient, see note below)
    (5e5, 0.19*np.log10(5e5) - 0.49),
    # 0.19*5.903090 - 0.49, about 0.63159 (documented coefficient, see note below)
    (8e5, 0.19*np.log10(8e5) - 0.49),
])
def test_400000_to_1000000(Re, expected):
    check(Re, expected)


def low(Re):
    # 24/Re + 3/16
    return 24/Re + 3/16


def second(Re):
    # 24/Re*(1 + 0.1315*Re**(0.82 - 0.05*log10(Re)))
    return 24/Re*(1 + 0.1315*Re**(0.82 - 0.05*np.log10(Re)))


def third(Re):
    # 24/Re*(1 + 0.1935*Re**0.6305)
    return 24/Re*(1 + 0.1935*Re**0.6305)


def poly(Re, *coefficients):
    # 10**(c0 + c1*w + c2*w**2 + ...), w = log10(Re)
    w = np.log10(Re)
    return 10**sum(c*w**i for i, c in enumerate(coefficients))


@pytest.mark.parametrize("Re, expected", [
    (0.0099, low(0.0099)),
    (0.0101, second(0.0101)),
    (19.9, second(19.9)),
    (20.1, third(20.1)),
    (259.0, third(259.0)),
    (261.0, poly(261.0, 1.6435, -1.1242, 0.1558)),
    (1499.0, poly(1499.0, 1.6435, -1.1242, 0.1558)),
    (1501.0, poly(1501.0, -2.4571, 2.5558, -0.9295, 0.1049)),
    (11999.0, poly(11999.0, -2.4571, 2.5558, -0.9295, 0.1049)),
    (12001.0, poly(12001.0, -1.9181, 0.6370, -0.0636)),
    (43999.0, poly(43999.0, -1.9181, 0.6370, -0.0636)),
    (44001.0, poly(44001.0, -4.3390, 1.5809, -0.1546)),
    (337999.0, poly(337999.0, -4.3390, 1.5809, -0.1546)),
    (338001.0, 29.78 - 5.3*np.log10(338001.0)),
    (399999.0, 29.78 - 5.3*np.log10(399999.0)),
    (400001.0, 0.19*np.log10(400001.0) - 0.49),
])
def test_each_side_of_range_limits(Re, expected):
    check(Re, expected)


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect 0.1*log10(Re) - 0.49, as I recall from Clift et al.; 0.19 makes C_D jump from about 0.09 to 0.57 at Re = 400000, so passing tests in this range only show agreement with the docstring, not with the source.
