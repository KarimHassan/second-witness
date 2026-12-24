import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-9)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.12*(1 + 0.1935*28.236) = 0.775634
    check(200.0, 0.7756342422322543)


@pytest.mark.parametrize("Re, expected", [
    (0.001, 24000.1875),  # 24/0.001 + 3/16 = 24000 + 0.1875
    (0.005, 4800.1875),   # 24/0.005 + 3/16 = 4800 + 0.1875
])
def test_creeping_flow(Re, expected):
    check(Re, expected)


def test_re_0p1():
    # w = -1, exponent = 0.82 + 0.05 = 0.87
    # 240*(1 + 0.1315*10**-0.87) = about 244.257
    check(0.1, 240.0 * (1.0 + 0.1315 * 10.0**-0.87))


def test_re_1():
    # w = 0: 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_re_10():
    # w = 1, exponent = 0.77
    # 2.4*(1 + 0.1315*10**0.77) = about 4.2584
    check(10.0, 2.4 * (1.0 + 0.1315 * 10.0**0.77))


def test_re_100():
    # 100**0.6305 = 10**1.261
    # 0.24*(1 + 0.1935*10**1.261) = about 1.0870
    check(100.0, 0.24 * (1.0 + 0.1935 * 10.0**1.261))


def test_re_1000():
    # w = 3: 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10.0**-0.3269)


def test_re_10000():
    # w = 4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(1e4, 10.0**-0.3923)


def test_re_20000():
    # w = 4.301030: -1.9181 + 2.739756 - 1.176527 = about -0.354871
    w = np.log10(20000.0)
    check(20000.0, 10.0**(-1.9181 + 0.6370*w - 0.0636*w**2))


def test_re_100000():
    # w = 5: -4.3390 + 7.9045 - 3.8650 = -0.2995
    check(1e5, 10.0**-0.2995)


@pytest.mark.parametrize("Re", [350000.0, 375000.0])
def test_drag_crisis(Re):
    # Re=350000: 29.78 - 5.3*5.544068 = about 0.39644
    # Re=375000: 29.78 - 5.3*5.574031 = about 0.23763
    check(Re, 29.78 - 5.3*np.log10(Re))


@pytest.mark.parametrize("Re, expected", [
    # 0.19*5.698970 - 0.49 = 0.592804 (documented form; see note below)
    (5e5, 0.19*np.log10(5e5) - 0.49),
    # 0.19*6 - 0.49 = 0.65 (documented form; see note below)
    (1e6, 0.65),
])
def test_supercritical_as_documented(Re, expected):
    check(Re, expected)


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1e6; I expect 0.1*log10(Re) - 0.49, as I recall Clift's table, because 0.19 makes C_D jump from about 0.089 to 0.574 at Re = 400000 (0.1 gives about 0.070), so passing the supercritical tests shows agreement with the docstring only, not correctness; check the source.
