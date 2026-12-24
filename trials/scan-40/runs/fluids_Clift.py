import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_stokes_region():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_stokes_region_very_small_re():
    # 24/1e-6 + 0.1875 = 24000000.1875
    check(1e-6, 24000000.1875)


def test_low_re_negative_log():
    # w = -1, exponent = 0.82 + 0.05 = 0.87
    # 240*(1 + 0.1315*0.1**0.87)
    check(0.1, 240.0 * (1.0 + 0.1315 * 0.1**0.87))


def test_re_one():
    # w = 0: 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_re_ten():
    # w = 1, exponent = 0.82 - 0.05 = 0.77
    # 2.4*(1 + 0.1315*10**0.77)
    check(10.0, 2.4 * (1.0 + 0.1315 * 10.0**0.77))


def test_re_100():
    # 0.24*(1 + 0.1935*100**0.6305), where 100**0.6305 = 10**1.261
    check(100.0, 0.24 * (1.0 + 0.1935 * 10.0**1.261))


def test_documented_example():
    # 0.12*(1 + 0.1935*200**0.6305) = 0.775634...
    check(200.0, 0.7756342422322543)


def test_re_1000():
    # w = 3: 1.6435 - 3*1.1242 + 9*0.1558 = 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10.0**-0.3269)


def test_re_10000():
    # w = 4: -2.4571 + 4*2.5558 - 16*0.9295 + 64*0.1049
    # = -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10.0**-0.3923)


def test_re_20000():
    # w = log10(20000); exponent = -1.9181 + 0.6370*w - 0.0636*w**2
    w = np.log10(20000.0)
    check(20000.0, 10.0**(-1.9181 + 0.6370 * w - 0.0636 * w**2))


def test_re_100000():
    # w = 5: -4.3390 + 5*1.5809 - 25*0.1546 = -4.3390 + 7.9045 - 3.865 = -0.2995
    check(100000.0, 10.0**-0.2995)


def test_drag_crisis_region():
    # 29.78 - 5.3*log10(370000), approximately 29.78 - 5.3*5.5682017 = 0.26853
    check(370000.0, 29.78 - 5.3 * np.log10(370000.0))

# NOT SETTLED: For 400000 < Re < 1e6, 0.19*log10(Re) - 0.49 looks wrong: it jumps from about 0.089 to 0.574 at Re = 400000. I would expect 0.1*log10(Re) - 0.49 (about 0.070 there), so this range is untested. Which coefficient does Clift et al. give?
# NOT SETTLED: The strict inequalities leave Re = 0.01, 20, 260, 1500, 12000, 44000, 338000 and 400000 unassigned, and adjacent formulas give different values. Which branch applies at each boundary?
# NOT SETTLED: The range is stated as Re <= 1e6, but no formula covers Re = 1e6 or says what happens above it. Should the function include 1e6 in the last branch, and should it raise or extrapolate beyond it?
