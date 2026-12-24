import numpy as np
import pytest

from fluids.drag import Clift


def approx(value):
    return pytest.approx(value, rel=1e-10, abs=0)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.12*(1 + 0.1935*28.2358) = 0.775634
    assert Clift(200) == approx(0.7756342422322543)


def test_creeping_flow_re_0_001():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    assert Clift(0.001) == approx(24000.1875)


def test_creeping_flow_re_0_005():
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    assert Clift(0.005) == approx(4800.1875)


def test_range_0_01_to_20_re_0_1():
    # w = -1; exponent = 0.82 - 0.05*(-1) = 0.87
    # 240*(1 + 0.1315*0.1**0.87) = 240*(1 + 0.1315*0.134896) = 244.2573
    assert Clift(0.1) == approx(240.0 * (1.0 + 0.1315 * 10.0**-0.87))


def test_range_0_01_to_20_re_1():
    # w = 0; 24*(1 + 0.1315*1) = 27.156
    assert Clift(1.0) == approx(27.156)


def test_range_0_01_to_20_re_10():
    # w = 1; exponent = 0.77
    # 2.4*(1 + 0.1315*10**0.77) = 2.4*(1 + 0.1315*5.888437) = 4.258391
    assert Clift(10.0) == approx(2.4 * (1.0 + 0.1315 * 10.0**0.77))


def test_range_20_to_260_re_100():
    # 100**0.6305 = 10**1.261
    # 0.24*(1 + 0.1935*10**1.261), approximately 1.0870
    assert Clift(100.0) == approx(0.24 * (1.0 + 0.1935 * 10.0**1.261))


def test_range_260_to_1500_re_1000():
    # w = 3; 1.6435 - 1.1242*3 + 0.1558*9 = -0.3269
    # CD = 10**-0.3269, approximately 0.4711
    assert Clift(1000.0) == approx(10.0**-0.3269)


def test_range_1500_to_12000_re_10000():
    # w = 4; -2.4571 + 2.5558*4 - 0.9295*16 + 0.1049*64
    # = -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    assert Clift(10000.0) == approx(10.0**-0.3923)


def test_range_12000_to_44000_re_20000():
    # w = log10(20000) = 4.3010300
    # -1.9181 + 0.6370*w - 0.0636*w**2 = -0.354871; CD approximately 0.4417
    w = np.log10(20000.0)
    assert Clift(20000.0) == approx(10.0**(-1.9181 + 0.6370*w - 0.0636*w**2))


def test_range_44000_to_338000_re_100000():
    # w = 5; -4.3390 + 1.5809*5 - 0.1546*25 = -0.2995
    assert Clift(100000.0) == approx(10.0**-0.2995)


def test_range_338000_to_400000_re_350000():
    # w = log10(350000) = 5.5440680
    # 29.78 - 5.3*w = 29.78 - 29.383561 = 0.396439
    assert Clift(350000.0) == approx(29.78 - 5.3 * np.log10(350000.0))


def test_range_400000_to_1000000_re_500000():
    # As documented: w = 5.6989700; 0.19*w - 0.49 = 0.592804
    # This constant is questioned in the notes below.
    assert Clift(500000.0) == approx(0.19 * np.log10(500000.0) - 0.49)


def test_upper_limit_of_range_re_1000000():
    # As documented: w = 6; 0.19*6 - 0.49 = 0.65
    # This constant is questioned in the notes below.
    assert Clift(1000000.0) == approx(0.65)


def _low(Re):
    w = np.log10(Re)
    return 24.0/Re*(1.0 + 0.1315*Re**(0.82 - 0.05*w))


def _mid(Re):
    return 24.0/Re*(1.0 + 0.1935*Re**0.6305)


def _log_poly(Re, coefficients):
    w = np.log10(Re)
    return 10.0**sum(c*w**i for i, c in enumerate(coefficients))


C260 = (1.6435, -1.1242, 0.1558)
C1500 = (-2.4571, 2.5558, -0.9295, 0.1049)
C12000 = (-1.9181, 0.6370, -0.0636)
C44000 = (-4.3390, 1.5809, -0.1546)


@pytest.mark.parametrize("Re, expected", [
    # each side of 0.01
    (0.0099, 24.0/0.0099 + 3.0/16.0),
    (0.0101, _low(0.0101)),
    # each side of 20
    (19.9, _low(19.9)),
    (20.1, _mid(20.1)),
    # each side of 260
    (259.0, _mid(259.0)),
    (261.0, _log_poly(261.0, C260)),
    # each side of 1500
    (1499.0, _log_poly(1499.0, C260)),
    (1501.0, _log_poly(1501.0, C1500)),
    # each side of 12000
    (11999.0, _log_poly(11999.0, C1500)),
    (12001.0, _log_poly(12001.0, C12000)),
    # each side of 44000
    (43999.0, _log_poly(43999.0, C12000)),
    (44001.0, _log_poly(44001.0, C44000)),
    # each side of 338000
    (337999.0, _log_poly(337999.0, C44000)),
    (338001.0, 29.78 - 5.3*np.log10(338001.0)),
    # each side of 400000
    (399999.0, 29.78 - 5.3*np.log10(399999.0)),
    (400001.0, 0.19*np.log10(400001.0) - 0.49),
])
def test_correct_branch_near_boundaries(Re, expected):
    assert Clift(Re) == approx(expected)


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1000000; I expect 0.1*log10(Re) - 0.49 (from recollection of Clift's table, please check the book), because the documented form jumps from about 0.089 to 0.574 at Re = 400000, so passing tests in this range only show agreement with the docstring.
