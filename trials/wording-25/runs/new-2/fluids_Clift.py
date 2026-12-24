import numpy as np
import pytest

from fluids.drag import Clift

RTOL = 1e-10


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=RTOL)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.7756342422322543 (documented)
    check(200.0, 0.7756342422322543)


def test_range_below_0_01():
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    check(0.005, 4800.1875)


def test_range_below_0_01_very_small_re():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_range_0_01_to_20_negative_log():
    # w = -1; exponent = 0.82 - 0.05*(-1) = 0.87
    # 24/0.1*(1 + 0.1315*0.1**0.87) = 240*(1 + 0.1315*10**-0.87)
    check(0.1, 240.0 * (1 + 0.1315 * 10**-0.87))


def test_range_0_01_to_20_unit_re():
    # w = 0; 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_range_0_01_to_20_positive_log():
    # w = 1; exponent = 0.82 - 0.05 = 0.77
    # 24/10*(1 + 0.1315*10**0.77)
    check(10.0, 2.4 * (1 + 0.1315 * 10**0.77))


def test_range_20_to_260():
    # 100**0.6305 = 10**(2*0.6305) = 10**1.261
    # 24/100*(1 + 0.1935*10**1.261)
    check(100.0, 0.24 * (1 + 0.1935 * 10**1.261))


def test_range_260_to_1500():
    # w = 3; 1.6435 - 3*1.1242 + 9*0.1558 = 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10**-0.3269)


def test_range_1500_to_12000():
    # w = 4; -2.4571 + 4*2.5558 - 16*0.9295 + 64*0.1049
    # = -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10**-0.3923)


def test_range_12000_to_44000():
    # w = log10(20000); 10**(-1.9181 + 0.6370*w - 0.0636*w**2)
    w = np.log10(20000.0)
    check(20000.0, 10**(-1.9181 + 0.6370 * w - 0.0636 * w**2))


def test_range_44000_to_338000():
    # w = 5; -4.3390 + 5*1.5809 - 25*0.1546 = -4.3390 + 7.9045 - 3.865 = -0.2995
    check(100000.0, 10**-0.2995)


def test_range_338000_to_400000():
    # 29.78 - 5.3*log10(350000) = 29.78 - 5.3*5.544068 = about 0.396439
    check(350000.0, 29.78 - 5.3 * np.log10(350000.0))


def test_range_400000_to_1000000():
    # 0.19*log10(500000) - 0.49 = 0.19*5.698970 - 0.49 = about 0.592804
    check(500000.0, 0.19 * np.log10(500000.0) - 0.49)


def test_range_400000_to_1000000_upper_part():
    # 0.19*log10(900000) - 0.49 = 0.19*5.954243 - 0.49 = about 0.641306
    check(900000.0, 0.19 * np.log10(900000.0) - 0.49)


@pytest.mark.parametrize("Re", [0.005, 1.0, 100.0, 1000.0, 10000.0,
                                20000.0, 100000.0, 350000.0, 500000.0])
def test_drag_coefficient_is_positive_and_finite(Re):
    # Every documented branch gives a positive, finite value at these points
    result = Clift(Re)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: C_D = 0.19 log10(Re) - 0.49 for 400000 < Re < 1e6, I would expect 0.1 log10(Re) - 0.49, because at Re = 400000 the previous range gives about 0.089, this formula about 0.574, and the 0.1 form about 0.070.
# LOOKS WRONG: C_D = 24/Re + 3/16 for Re < 0.01, I would expect 24/Re*(1 + 3Re/16) = 24/Re + 4.5, the Oseen correction, although the printed form may be copied from the source table.
