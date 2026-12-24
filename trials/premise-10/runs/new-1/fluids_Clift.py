import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.12*(1 + 5.4636) = 0.775634
    check(200.0, 0.7756342422322543)


@pytest.mark.parametrize("Re, expected", [
    # 24/0.001 + 3/16 = 24000 + 0.1875
    (0.001, 24000.1875),
    # 24/0.005 + 3/16 = 4800 + 0.1875
    (0.005, 4800.1875),
])
def test_range_below_0_01(Re, expected):
    check(Re, expected)


@pytest.mark.parametrize("Re, expected", [
    # w=-1, power=0.87: 240*(1 + 0.1315*10**-0.87) ~ 244.2573
    (0.1, 240.0 * (1 + 0.1315 * 10**-0.87)),
    # w=0: 24*(1 + 0.1315) = 27.156
    (1.0, 27.156),
    # w=1, power=0.77: 2.4*(1 + 0.1315*10**0.77) ~ 4.2584
    (10.0, 2.4 * (1 + 0.1315 * 10**0.77)),
])
def test_range_0_01_to_20(Re, expected):
    check(Re, expected)


def test_range_20_to_260():
    # 100**0.6305 = 10**1.261: 0.24*(1 + 0.1935*10**1.261) ~ 1.0870
    check(100.0, 0.24 * (1 + 0.1935 * 10**1.261))


def test_range_260_to_1500():
    # w=3: 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10**-0.3269)


def test_range_1500_to_12000():
    # w=4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10**-0.3923)


def test_range_12000_to_44000():
    # w=log10(20000)=4.30103: -1.9181 + 0.6370*w - 0.0636*w**2 ~ -0.35487
    w = np.log10(20000.0)
    check(20000.0, 10**(-1.9181 + 0.6370 * w - 0.0636 * w**2))


def test_range_44000_to_338000():
    # w=5: -4.3390 + 7.9045 - 3.8650 = -0.2995
    check(100000.0, 10**-0.2995)


def test_range_338000_to_400000():
    # w=log10(350000)=5.544068: 29.78 - 5.3*w ~ 0.39644
    check(350000.0, 29.78 - 5.3 * np.log10(350000.0))


def test_range_400000_to_1000000_as_documented():
    # Follows the docstring's coefficient, which appears wrong (see note below).
    # w=log10(500000)=5.698970: 0.19*w - 0.49 ~ 0.59280
    check(500000.0, 0.19 * np.log10(500000.0) - 0.49)


@pytest.mark.parametrize("Re, log_cd", [
    # Just inside the ends of the polynomial ranges; each exponent is the
    # documented polynomial evaluated at w=log10(Re)
    (261.0, lambda w: 1.6435 - 1.1242 * w + 0.1558 * w**2),
    (1499.0, lambda w: 1.6435 - 1.1242 * w + 0.1558 * w**2),
    (1501.0, lambda w: -2.4571 + 2.5558 * w - 0.9295 * w**2 + 0.1049 * w**3),
    (11999.0, lambda w: -2.4571 + 2.5558 * w - 0.9295 * w**2 + 0.1049 * w**3),
    (12001.0, lambda w: -1.9181 + 0.6370 * w - 0.0636 * w**2),
    (43999.0, lambda w: -1.9181 + 0.6370 * w - 0.0636 * w**2),
    (44001.0, lambda w: -4.3390 + 1.5809 * w - 0.1546 * w**2),
    (337999.0, lambda w: -4.3390 + 1.5809 * w - 0.1546 * w**2),
])
def test_polynomial_range_ends(Re, log_cd):
    check(Re, 10**log_cd(np.log10(Re)))


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect 0.1*log10(Re) - 0.49 (Clift et al., from memory), because 0.19 jumps from about 0.089 to 0.574 at Re = 400000, so a pass of the matching test is not evidence of correctness.
