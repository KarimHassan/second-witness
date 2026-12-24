import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_creeping_flow_re_0_001():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_creeping_flow_re_0_005():
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    check(0.005, 4800.1875)


def test_low_re_0_1():
    # log10 = -1, exponent = 0.82 + 0.05 = 0.87
    # 240*(1 + 0.1315*0.1**0.87) ~= 244.257
    check(0.1, 240.0 * (1 + 0.1315 * 0.1**0.87))


def test_low_re_1():
    # log10 = 0; 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_low_re_10():
    # log10 = 1, exponent = 0.77
    # 2.4*(1 + 0.1315*10**0.77) ~= 4.2584
    check(10.0, 2.4 * (1 + 0.1315 * 10**0.77))


def test_intermediate_re_100():
    # 0.24*(1 + 0.1935*100**0.6305) ~= 1.08702
    check(100.0, 0.24 * (1 + 0.1935 * 100**0.6305))


def test_documented_example_re_200():
    # 0.12*(1 + 0.1935*200**0.6305) ~= 0.7756342422
    check(200.0, 0.7756342422322543)


def test_range_260_to_1500():
    # log10 = 3: 1.6435 - 3.3726 + 1.4022 = -0.3269
    # 10**-0.3269 ~= 0.4711
    check(1000.0, 10**-0.3269)


def test_range_1500_to_12000():
    # log10 = 4: -2.4571 + 10.2232 - 14.8720 + 6.7136 = -0.3923
    # 10**-0.3923 ~= 0.4052
    check(10000.0, 10**-0.3923)


def test_range_12000_to_44000():
    # w = log10(20000) ~= 4.30103
    # -1.9181 + 0.6370*w - 0.0636*w**2 ~= -0.35487; 10**that ~= 0.4417
    w = np.log10(20000.0)
    check(20000.0, 10 ** (-1.9181 + 0.6370 * w - 0.0636 * w**2))


def test_range_44000_to_338000():
    # log10 = 5: -4.3390 + 7.9045 - 3.8650 = -0.2995
    # 10**-0.2995 ~= 0.5018
    check(100000.0, 10**-0.2995)


def test_drag_crisis_re_350000():
    # 29.78 - 5.3*5.544068 ~= 0.39644
    check(350000.0, 29.78 - 5.3 * np.log10(350000.0))


def test_drag_crisis_re_390000():
    # 29.78 - 5.3*5.591065 ~= 0.14736
    check(390000.0, 29.78 - 5.3 * np.log10(390000.0))


def test_supercritical_re_500000_as_documented():
    # 0.19*5.698970 - 0.49 ~= 0.59280
    # This follows the docstring, whose coefficient is disputed below.
    check(500000.0, 0.19 * np.log10(500000.0) - 0.49)


def test_supercritical_re_800000_as_documented():
    # 0.19*5.903090 - 0.49 ~= 0.63159
    # This follows the docstring, whose coefficient is disputed below.
    check(800000.0, 0.19 * np.log10(800000.0) - 0.49)


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect 0.1*log10(Re) - 0.49, because that is the Clift et al. table as I recall it and it nearly joins the previous branch at Re=400000 (0.070 vs 0.089, whereas 0.19 gives 0.574); passing the two supercritical tests shows agreement with the docstring only, so check the source.
