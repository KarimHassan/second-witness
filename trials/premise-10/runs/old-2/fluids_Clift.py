import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10, abs=0)


def test_documented_example():
    # 200^0.6305 = 28.2357; 24/200*(1 + 0.1935*28.2357) = 0.775634
    check(200.0, 0.7756342422322543)


def test_creeping_flow_re_0_001():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_creeping_flow_re_0_005():
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    check(0.005, 4800.1875)


def test_range_0_01_to_20_re_0_1():
    # w=-1, exponent=0.87; 240*(1 + 0.1315*0.134896) = 244.2573
    check(0.1, 240.0 * (1.0 + 0.1315 * 10.0**-0.87))


def test_range_0_01_to_20_re_1():
    # w=0; 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_range_0_01_to_20_re_10():
    # w=1, exponent=0.77; 2.4*(1 + 0.1315*5.888437) = 4.258390
    check(10.0, 2.4 * (1.0 + 0.1315 * 10.0**0.77))


def test_range_20_to_260_re_100():
    # 100^0.6305 = 10^1.261 = 18.23896; 0.24*(1 + 0.1935*18.23896) = 1.087017
    check(100.0, 0.24 * (1.0 + 0.1935 * 10.0**1.261))


def test_range_260_to_1500_re_1000():
    # w=3: 1.6435 - 3.3726 + 1.4022 = -0.3269; 10^-0.3269 = 0.471086
    check(1000.0, 10.0**-0.3269)


def test_range_1500_to_12000_re_10000():
    # w=4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923; 10^-0.3923 = 0.405228
    check(10000.0, 10.0**-0.3923)


def test_range_12000_to_44000_re_20000():
    # w=4.301030: -1.9181 + 2.739756 - 1.176527 = -0.354871; 10^-0.354871 = 0.44170
    w = np.log10(20000.0)
    check(20000.0, 10.0**(-1.9181 + 0.6370*w - 0.0636*w**2))


def test_range_44000_to_338000_re_100000():
    # w=5: -4.3390 + 7.9045 - 3.865 = -0.2995; 10^-0.2995 = 0.501765
    check(100000.0, 10.0**-0.2995)


def test_range_338000_to_400000_re_350000():
    # w=5.544068: 29.78 - 5.3*5.544068 = 29.78 - 29.383560 = 0.396440
    check(350000.0, 29.78 - 5.3*np.log10(350000.0))


def test_range_400000_to_1000000_re_500000():
    # As documented (see LOOKS WRONG below):
    # w=5.698970: 0.19*5.698970 - 0.49 = 1.082804 - 0.49 = 0.592804
    check(500000.0, 0.19*np.log10(500000.0) - 0.49)


def test_range_400000_to_1000000_re_800000():
    # As documented (see LOOKS WRONG below):
    # w=5.903090: 0.19*5.903090 - 0.49 = 1.121587 - 0.49 = 0.631587
    check(800000.0, 0.19*np.log10(800000.0) - 0.49)


def test_just_below_re_20():
    # w=log10(19): 24/19*(1 + 0.1315*19^(0.82 - 0.05*w))
    w = np.log10(19.0)
    check(19.0, 24.0/19.0*(1.0 + 0.1315*19.0**(0.82 - 0.05*w)))


def test_just_above_re_20():
    # 24/21*(1 + 0.1935*21^0.6305)
    check(21.0, 24.0/21.0*(1.0 + 0.1935*21.0**0.6305))


def test_just_above_re_260():
    # w=log10(270): 10^(1.6435 - 1.1242*w + 0.1558*w^2)
    w = np.log10(270.0)
    check(270.0, 10.0**(1.6435 - 1.1242*w + 0.1558*w**2))


def test_just_above_re_1500():
    # w=log10(1600): 10^(-2.4571 + 2.5558*w - 0.9295*w^2 + 0.1049*w^3)
    w = np.log10(1600.0)
    check(1600.0, 10.0**(-2.4571 + 2.5558*w - 0.9295*w**2 + 0.1049*w**3))


def test_just_above_re_12000():
    # w=log10(12500): 10^(-1.9181 + 0.6370*w - 0.0636*w^2)
    w = np.log10(12500.0)
    check(12500.0, 10.0**(-1.9181 + 0.6370*w - 0.0636*w**2))


def test_just_above_re_44000():
    # w=log10(45000): 10^(-4.3390 + 1.5809*w - 0.1546*w^2)
    w = np.log10(45000.0)
    check(45000.0, 10.0**(-4.3390 + 1.5809*w - 0.1546*w**2))


# LOOKS WRONG: C_D = 0.19 log10(Re) - 0.49 for 400000 < Re < 1000000; I expect 0.1 log10(Re) - 0.49 (Clift's table as I recall it), because at Re=400000 the stated form gives 0.574 against 0.089 from the preceding range, while 0.1 gives 0.070, so the two 0.19 tests above should not be taken as proof of correctness.
# LOOKS WRONG: C_D = 24/Re + 3/16 for Re < 0.01; Oseen's correction would give 24/Re*(1 + 3 Re/16) = 24/Re + 4.5, although I recall Clift's table printing the 3/16 form, so check the original.
