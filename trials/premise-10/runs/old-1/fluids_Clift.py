import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_below_0p01():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_range_0p01_to_20_at_0p1():
    # w = -1, exponent = 0.82 + 0.05 = 0.87
    # 240*(1 + 0.1315*10**-0.87) ~ 240*1.017739 ~ 244.26
    check(0.1, 240.0 * (1.0 + 0.1315 * 10.0**-0.87))


def test_range_0p01_to_20_at_1():
    # w = 0: 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_range_0p01_to_20_at_10():
    # w = 1, exponent = 0.77
    # 2.4*(1 + 0.1315*10**0.77) ~ 2.4*1.774329 ~ 4.2584
    check(10.0, 2.4 * (1.0 + 0.1315 * 10.0**0.77))


def test_range_20_to_260():
    # 100**0.6305 = 10**1.261
    # 0.24*(1 + 0.1935*10**1.261) ~ 0.24*4.52925 ~ 1.0870
    check(100.0, 0.24 * (1.0 + 0.1935 * 10.0**1.261))


def test_docstring_example():
    # 0.12*(1 + 0.1935*200**0.6305) ~ 0.77563
    check(200.0, 0.7756342422322543)


def test_range_260_to_1500():
    # w = 3: 1.6435 - 3.3726 + 1.4022 = -0.3269; 10**-0.3269 ~ 0.4711
    check(1000.0, 10.0**-0.3269)


def test_range_1500_to_12000():
    # w = 4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923; 10**-0.3923 ~ 0.4052
    check(1e4, 10.0**-0.3923)


def test_range_12000_to_44000():
    # w = log10(2e4) ~ 4.301030
    # -1.9181 + 2.739756 - 1.176527 ~ -0.354871; 10**that ~ 0.4417
    w = np.log10(2e4)
    check(2e4, 10.0**(-1.9181 + 0.6370*w - 0.0636*w**2))


def test_range_44000_to_338000():
    # w = 5: -4.3390 + 7.9045 - 3.865 = -0.2995; 10**-0.2995 ~ 0.5018
    check(1e5, 10.0**-0.2995)


def test_range_338000_to_400000():
    # w = log10(3.5e5) ~ 5.544068; 29.78 - 29.383561 ~ 0.396439
    check(3.5e5, 29.78 - 5.3*np.log10(3.5e5))


def test_range_400000_to_1000000():
    # As documented (see LOOKS WRONG below about the 0.19 coefficient)
    # w = log10(5e5) ~ 5.698970; 0.19*w - 0.49 ~ 0.592804
    check(5e5, 0.19*np.log10(5e5) - 0.49)


def test_just_above_0p01_uses_second_range():
    # w = log10(0.011); 24/0.011*(1 + 0.1315*0.011**(0.82 - 0.05*w))
    w = np.log10(0.011)
    check(0.011, 24.0/0.011*(1.0 + 0.1315*0.011**(0.82 - 0.05*w)))


def test_just_above_20_uses_third_range():
    # 24/21*(1 + 0.1935*21**0.6305)
    check(21.0, 24.0/21.0*(1.0 + 0.1935*21.0**0.6305))


def test_just_above_260_uses_fourth_range():
    # 10**(1.6435 - 1.1242*w + 0.1558*w**2), w = log10(270)
    w = np.log10(270.0)
    check(270.0, 10.0**(1.6435 - 1.1242*w + 0.1558*w**2))


# LOOKS WRONG: C_D = 0.19 log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect 0.1 log10(Re) - 0.49 (recalled from Clift et al., please verify), because at Re = 4e5 the previous range gives about 0.089, while 0.19 gives 0.574 and 0.1 gives 0.070.
# LOOKS WRONG: C_D = 24/Re + 3/16 for Re < 0.01, Oseen's correction would be 24/Re*(1 + 3Re/16) = 24/Re + 4.5, although the printed source table may itself use 3/16, so check it against the original.
