import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-9)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305), as printed in the documentation
    check(200.0, 0.7756342422322543)


def test_very_low_re():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_re_below_first_boundary():
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    check(0.005, 4800.1875)


def test_re_0_1():
    # log10 = -1; exponent = 0.82 + 0.05 = 0.87
    # 24/0.1*(1 + 0.1315*0.1**0.87) = 240*(1 + 0.1315*10**-0.87)
    check(0.1, 240.0 * (1.0 + 0.1315 * 10.0**-0.87))


def test_re_1():
    # log10 = 0; 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_re_10():
    # log10 = 1; exponent = 0.77; 2.4*(1 + 0.1315*10**0.77)
    check(10.0, 2.4 * (1.0 + 0.1315 * 10.0**0.77))


def test_re_100():
    # 100**0.6305 = 10**1.261; 0.24*(1 + 0.1935*10**1.261)
    check(100.0, 0.24 * (1.0 + 0.1935 * 10.0**1.261))


def test_re_1000():
    # log10 = 3; 1.6435 - 3*1.1242 + 9*0.1558
    # = 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10.0**-0.3269)


def test_re_10000():
    # log10 = 4; -2.4571 + 4*2.5558 - 16*0.9295 + 64*0.1049
    # = -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10.0**-0.3923)


def test_re_10_to_4_5():
    # log10 = 4.5; -1.9181 + 4.5*0.6370 - 20.25*0.0636
    # = -1.9181 + 2.8665 - 1.2879 = -0.3395
    check(10.0**4.5, 10.0**-0.3395)


def test_re_100000():
    # log10 = 5; -4.3390 + 5*1.5809 - 25*0.1546
    # = -4.3390 + 7.9045 - 3.8650 = -0.2995
    check(1e5, 10.0**-0.2995)


def test_re_350000():
    # 29.78 - 5.3*log10(350000), with log10(350000) = 5.544068...
    check(350000.0, 29.78 - 5.3 * np.log10(350000.0))


def test_re_390000():
    # 29.78 - 5.3*log10(390000), with log10(390000) = 5.591065...
    check(390000.0, 29.78 - 5.3 * np.log10(390000.0))


def test_re_500000():
    # 0.19*log10(500000) - 0.49 = 0.19*5.698970... - 0.49 = 0.592804...
    check(500000.0, 0.19 * np.log10(500000.0) - 0.49)


def test_re_800000():
    # 0.19*log10(800000) - 0.49 = 0.19*5.903090... - 0.49 = 0.631587...
    check(800000.0, 0.19 * np.log10(800000.0) - 0.49)


# LOOKS WRONG: C_D = 0.19 log10(Re) - 0.49 for 400000 < Re < 1e6, I would expect 0.1 log10(Re) - 0.49 (as I recall Clift's table), since C_D otherwise jumps from about 0.09 to 0.57 at Re = 400000; the two 500000/800000 tests follow the documented 0.19 and do not validate it.
# LOOKS WRONG: C_D = 24/Re + 3/16 for Re < 0.01, but the Oseen correction is 24/Re*(1 + 3Re/16) = 24/Re + 4.5, which also nearly matches the next range at Re = 0.01; the documented form may be copied from the source table, so check it there.
