import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-8)


def test_creeping_flow_re_0_001():
    # 24/0.001 + 3/16 = 24000 + 0.1875
    check(0.001, 24000.1875)


def test_creeping_flow_re_0_005():
    # 24/0.005 + 3/16 = 4800 + 0.1875
    check(0.005, 4800.1875)


def test_low_re_0_1():
    # w = -1, exponent = 0.82 - 0.05*(-1) = 0.87
    # 240*(1 + 0.1315*10**-0.87)
    check(0.1, 240.0 * (1 + 0.1315 * 10**-0.87))


def test_low_re_1():
    # w = 0, 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_low_re_10():
    # w = 1, exponent = 0.77
    # 2.4*(1 + 0.1315*10**0.77)
    check(10.0, 2.4 * (1 + 0.1315 * 10**0.77))


def test_range_20_to_260_re_100():
    # 100**0.6305 = 10**1.261
    # 0.24*(1 + 0.1935*10**1.261)
    check(100.0, 0.24 * (1 + 0.1935 * 10**1.261))


def test_documented_example_re_200():
    # 0.12*(1 + 0.1935*200**0.6305), value as printed in the docstring
    check(200.0, 0.7756342422322543)


def test_range_260_to_1500_re_10_pow_2_5():
    # w = 2.5: 1.6435 - 2.8105 + 0.97375 = -0.19325
    check(10**2.5, 10**-0.19325)


def test_range_260_to_1500_re_1000():
    # w = 3: 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10**-0.3269)


def test_range_1500_to_12000_re_10_pow_3_5():
    # w = 3.5: -2.4571 + 8.9453 - 11.386375 + 4.4975875 = -0.4005875
    check(10**3.5, 10**-0.4005875)


def test_range_1500_to_12000_re_10000():
    # w = 4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10**-0.3923)


def test_range_12000_to_44000_re_10_pow_4_5():
    # w = 4.5: -1.9181 + 2.8665 - 1.2879 = -0.3395
    check(10**4.5, 10**-0.3395)


def test_range_44000_to_338000_re_100000():
    # w = 5: -4.3390 + 7.9045 - 3.8650 = -0.2995
    check(1e5, 10**-0.2995)


def test_range_44000_to_338000_re_10_pow_5_5():
    # w = 5.5: -4.3390 + 8.69495 - 4.67665 = -0.3207
    check(10**5.5, 10**-0.3207)


def test_range_338000_to_400000_re_350000():
    # w = log10(350000) = 5.544068044350276
    # 29.78 - 5.3*w
    check(350000.0, 29.78 - 5.3 * 5.544068044350276)


def test_range_338000_to_400000_re_390000():
    # w = log10(390000) = 5.591064607026499
    # 29.78 - 5.3*w
    check(390000.0, 29.78 - 5.3 * 5.591064607026499)


# The two tests below follow the docstring's 0.19 coefficient, which I believe
# is wrong (see the note at the end). Passing them shows agreement with the
# docstring only, not with the Clift correlation.

def test_range_400000_to_1000000_re_500000_as_documented():
    # w = log10(500000) = 5.698970004336019
    # 0.19*w - 0.49 = 0.5928043...
    check(500000.0, 0.19 * 5.698970004336019 - 0.49)


def test_range_400000_to_1000000_re_900000_as_documented():
    # w = log10(900000) = 5.954242509439325
    # 0.19*w - 0.49 = 0.6413060...
    check(900000.0, 0.19 * 5.954242509439325 - 0.49)


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect 0.1*log10(Re) - 0.49 (Clift et al., from memory, so check the book), because 0.19 makes C_D jump from about 0.09 to 0.57 at Re = 400000, while 0.1 gives about 0.07 there and 0.11 at Re = 1e6.
