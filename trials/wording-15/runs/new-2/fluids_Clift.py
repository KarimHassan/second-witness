import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305), value as printed in the docstring
    check(200.0, 0.7756342422322543)


@pytest.mark.parametrize("Re, expected", [
    (0.001, 24000.1875),  # 24/0.001 + 3/16 = 24000 + 0.1875
    (0.005, 4800.1875),   # 24/0.005 + 3/16 = 4800 + 0.1875
])
def test_stokes_range(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # w = -1, exponent = 0.82 + 0.05 = 0.87; 24/0.1 = 240
    (0.1, 240.0 * (1 + 0.1315 * 10**-0.87)),
    # w = 0, 1**0.82 = 1; 24*(1 + 0.1315) = 27.156
    (1.0, 27.156),
    # w = 1, exponent = 0.82 - 0.05 = 0.77; 24/10 = 2.4
    (10.0, 2.4 * (1 + 0.1315 * 10**0.77)),
])
def test_range_001_to_20(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # 24/50 = 0.48
    (50.0, 0.48 * (1 + 0.1935 * 50.0**0.6305)),
    # 24/100 = 0.24; 100**0.6305 = 10**1.261
    (100.0, 0.24 * (1 + 0.1935 * 10**1.261)),
])
def test_range_20_to_260(Re, expected):
    check(Re, expected)


def test_range_260_to_1500():
    # w = 3: 1.6435 - 1.1242*3 + 0.1558*9
    #      = 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10**-0.3269)


def test_range_1500_to_12000():
    # w = 4: -2.4571 + 2.5558*4 - 0.9295*16 + 0.1049*64
    #      = -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10**-0.3923)


def test_range_12000_to_44000():
    # w = log10(20000); log10(Cd) = -1.9181 + 0.6370*w - 0.0636*w**2
    w = np.log10(20000.0)
    check(20000.0, 10**(-1.9181 + 0.6370 * w - 0.0636 * w**2))


def test_range_44000_to_338000():
    # w = 5: -4.3390 + 1.5809*5 - 0.1546*25
    #      = -4.3390 + 7.9045 - 3.865 = -0.2995
    check(100000.0, 10**-0.2995)


def test_range_338000_to_400000():
    # Cd = 29.78 - 5.3*log10(375000)
    check(375000.0, 29.78 - 5.3 * np.log10(375000.0))


def test_range_400000_to_1000000_as_documented():
    # Documented equation: 0.19*log10(5e5) - 0.49
    # This coefficient is suspect; see the note at the end of the file.
    check(500000.0, 0.19 * np.log10(500000.0) - 0.49)


# LOOKS WRONG: Cd = 0.19*log10(Re) - 0.49 for 400000 < Re < 1e6, I would expect 0.1*log10(Re) - 0.49 (Clift et al. Table 5.2 as I recall it), because at Re = 4e5 the documented form jumps from 0.089 to 0.574 while 0.1 gives 0.070; a pass of the last test shows agreement with the docstring only, so check the source.
