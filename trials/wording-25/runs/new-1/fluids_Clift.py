import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def stokes(Re):
    return 24.0 / Re + 3.0 / 16.0


def low(Re):
    return 24.0 / Re * (1.0 + 0.1315 * Re ** (0.82 - 0.05 * np.log10(Re)))


def intermediate(Re):
    return 24.0 / Re * (1.0 + 0.1935 * Re**0.6305)


def log_poly(Re, coefficients):
    w = np.log10(Re)
    return 10.0 ** sum(c * w**i for i, c in enumerate(coefficients))


R4 = (1.6435, -1.1242, 0.1558)
R5 = (-2.4571, 2.5558, -0.9295, 0.1049)
R6 = (-1.9181, 0.6370, -0.0636)
R7 = (-4.3390, 1.5809, -0.1546)


@pytest.mark.parametrize("Re, expected", [
    (0.001, 24000.1875),  # 24/0.001 + 3/16 = 24000 + 0.1875
    (0.005, 4800.1875),   # 24/0.005 + 3/16 = 4800 + 0.1875
])
def test_creeping_flow(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # w=-1, exponent 0.82+0.05=0.87; 240*(1 + 0.1315*0.1**0.87)
    (0.1, 240.0 * (1.0 + 0.1315 * 10.0**-0.87)),
    # w=0; 24*(1 + 0.1315) = 27.156
    (1.0, 27.156),
    # w=1, exponent 0.82-0.05=0.77; 2.4*(1 + 0.1315*10**0.77)
    (10.0, 2.4 * (1.0 + 0.1315 * 10.0**0.77)),
])
def test_range_0p01_to_20(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # 100**0.6305 = 10**1.261; 0.24*(1 + 0.1935*10**1.261)
    (100.0, 0.24 * (1.0 + 0.1935 * 10.0**1.261)),
    # 24/200 = 0.12; 0.12*(1 + 0.1935*200**0.6305)
    (200.0, 0.12 * (1.0 + 0.1935 * 200.0**0.6305)),
])
def test_range_20_to_260(Re, expected):
    check(Re, expected)


def test_documented_example():
    # docstring: Clift(200) = 0.7756342422322543
    check(200.0, 0.7756342422322543)


def test_range_260_to_1500():
    # w=3: 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10.0**-0.3269)


def test_range_1500_to_12000():
    # w=4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10.0**-0.3923)


def test_range_12000_to_44000():
    # w=log10(20000): 10**(-1.9181 + 0.6370w - 0.0636w**2)
    check(20000.0, log_poly(20000.0, R6))


def test_range_44000_to_338000():
    # w=5: -4.3390 + 7.9045 - 3.865 = -0.2995
    check(100000.0, 10.0**-0.2995)


@pytest.mark.parametrize("Re", [350000.0, 390000.0])
def test_range_338000_to_400000(Re):
    # 29.78 - 5.3*log10(Re); about 0.3964 at 3.5e5 and 0.1474 at 3.9e5
    check(Re, 29.78 - 5.3 * np.log10(Re))


@pytest.mark.parametrize("Re", [500000.0, 800000.0])
def test_range_400000_to_1000000(Re):
    # As documented: 0.19*log10(Re) - 0.49; about 0.5928 at 5e5 and 0.6316 at 8e5
    # The documented 0.19 is questioned in the notes below.
    check(Re, 0.19 * np.log10(Re) - 0.49)


@pytest.mark.parametrize("Re, formula", [
    (0.0099, stokes),
    (0.0101, low),
    (19.9, low),
    (20.1, intermediate),
    (259.0, intermediate),
    (261.0, lambda Re: log_poly(Re, R4)),
    (1499.0, lambda Re: log_poly(Re, R4)),
    (1501.0, lambda Re: log_poly(Re, R5)),
    (11999.0, lambda Re: log_poly(Re, R5)),
    (12001.0, lambda Re: log_poly(Re, R6)),
    (43999.0, lambda Re: log_poly(Re, R6)),
    (44001.0, lambda Re: log_poly(Re, R7)),
    (337999.0, lambda Re: log_poly(Re, R7)),
    (338001.0, lambda Re: 29.78 - 5.3 * np.log10(Re)),
    (399999.0, lambda Re: 29.78 - 5.3 * np.log10(Re)),
    (400001.0, lambda Re: 0.19 * np.log10(Re) - 0.49),
])
def test_correct_branch_on_each_side_of_limits(Re, formula):
    # expected value is the documented equation for the interval containing Re
    check(Re, formula(Re))


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 4e5 < Re < 1e6, expected 0.1*log10(Re) - 0.49 (Clift's correlation as I recall it), since 0.19 makes C_D jump from about 0.089 to 0.574 at Re = 4e5; verify against the source, as the tests for this range follow the docstring.
