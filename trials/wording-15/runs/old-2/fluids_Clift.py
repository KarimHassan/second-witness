import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-9)


def test_creeping_flow_re_0_001():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_creeping_flow_re_0_005():
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    check(0.005, 4800.1875)


def test_low_range_re_0_1():
    # w = -1; exponent = 0.82 - 0.05*(-1) = 0.87
    # 24/0.1 * (1 + 0.1315*0.1**0.87) = 240*(1 + 0.1315*10**-0.87)
    check(0.1, 240.0 * (1 + 0.1315 * 10**-0.87))


def test_low_range_re_1():
    # w = 0; 24*(1 + 0.1315*1) = 27.156
    check(1.0, 27.156)


def test_low_range_re_10():
    # w = 1; exponent = 0.82 - 0.05 = 0.77
    # 2.4*(1 + 0.1315*10**0.77)
    check(10.0, 2.4 * (1 + 0.1315 * 10**0.77))


def test_second_range_re_100():
    # 24/100 * (1 + 0.1935*100**0.6305) = 0.24*(1 + 0.1935*10**1.261)
    check(100.0, 0.24 * (1 + 0.1935 * 10**1.261))


def test_documented_example_re_200():
    # 0.12*(1 + 0.1935*200**0.6305) = 0.12*(1 + 0.1935*28.236) = 0.775634...
    check(200.0, 0.7756342422322543)


def test_range_260_to_1500_re_1000():
    # w = 3; 1.6435 - 1.1242*3 + 0.1558*9 = 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10**-0.3269)


def test_range_1500_to_12000_re_10000():
    # w = 4; -2.4571 + 2.5558*4 - 0.9295*16 + 0.1049*64
    # = -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10**-0.3923)


def test_range_12000_to_44000():
    # w = 4.5; -1.9181 + 0.6370*4.5 - 0.0636*20.25
    # = -1.9181 + 2.8665 - 1.2879 = -0.3395
    check(10**4.5, 10**-0.3395)


def test_range_44000_to_338000_re_100000():
    # w = 5; -4.3390 + 1.5809*5 - 0.1546*25
    # = -4.3390 + 7.9045 - 3.865 = -0.2995
    check(100000.0, 10**-0.2995)


def test_range_338000_to_400000():
    # w = 5.55; 29.78 - 5.3*5.55 = 29.78 - 29.415 = 0.365
    check(10**5.55, 0.365)


def test_range_400000_to_1000000():
    # w = 5.8; 0.19*5.8 - 0.49 = 1.102 - 0.49 = 0.612
    check(10**5.8, 0.612)


@pytest.mark.parametrize("Re", [0.005, 1.0, 100.0, 1000.0, 1e4, 3e4, 1e5, 3.5e5, 6e5])
def test_drag_coefficient_is_positive_and_finite(Re):
    # Every documented branch gives a positive, finite value at these points
    result = Clift(Re)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect a value continuing from about 0.09 (I recall 0.19 - 4e4/Re, so check the book), because the stated form jumps from 0.089 to 0.574 at Re = 400000 and undoes the drag crisis.
# LOOKS WRONG: C_D = 24/Re + 3/16 for Re < 0.01, Oseen's correction would be 24/Re*(1 + 3*Re/16) = 24/Re + 4.5, so check the constant against the book, although the effect is below 0.2% in this range.
