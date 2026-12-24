import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-9, abs=0)


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.7756342422322543 (documented)
    check(200.0, 0.7756342422322543)


def test_creeping_range_re_0_001():
    # 24/0.001 + 3/16 = 24000 + 0.1875 = 24000.1875
    check(0.001, 24000.1875)


def test_creeping_range_re_0_005():
    # 24/0.005 + 3/16 = 4800 + 0.1875 = 4800.1875
    check(0.005, 4800.1875)


def test_second_range_re_0_1():
    # log10(0.1) = -1; exponent = 0.82 + 0.05 = 0.87
    # 24/0.1*(1 + 0.1315*0.1**0.87) = 240*(1 + 0.1315*10**-0.87)
    check(0.1, 240.0 * (1.0 + 0.1315 * 10.0 ** -0.87))


def test_second_range_re_1():
    # log10(1) = 0; 24*(1 + 0.1315) = 27.156
    check(1.0, 27.156)


def test_second_range_re_10():
    # log10(10) = 1; exponent = 0.82 - 0.05 = 0.77
    # 2.4*(1 + 0.1315*10**0.77)
    check(10.0, 2.4 * (1.0 + 0.1315 * 10.0 ** 0.77))


def test_third_range_re_100():
    # 100**0.6305 = 10**1.261
    # 0.24*(1 + 0.1935*10**1.261)
    check(100.0, 0.24 * (1.0 + 0.1935 * 10.0 ** 1.261))


def test_fourth_range_re_1000():
    # w = 3: 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10.0 ** -0.3269)


def test_fifth_range_re_10000():
    # w = 4: -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    check(10000.0, 10.0 ** -0.3923)


def test_sixth_range_re_10_to_4_5():
    # w = 4.5: -1.9181 + 2.8665 - 1.2879 = -0.3395
    check(10.0 ** 4.5, 10.0 ** -0.3395)


def test_seventh_range_re_100000():
    # w = 5: -4.3390 + 7.9045 - 3.8650 = -0.2995
    check(1.0e5, 10.0 ** -0.2995)


def test_eighth_range_re_10_to_5_55():
    # w = 5.55: 29.78 - 5.3*5.55 = 29.78 - 29.415 = 0.365
    check(10.0 ** 5.55, 0.365)


def test_ninth_range_re_10_to_5_8():
    # documented form, w = 5.8: 0.19*5.8 - 0.49 = 1.102 - 0.49 = 0.612
    check(10.0 ** 5.8, 0.612)


def second(Re):
    w = np.log10(Re)
    return 24.0 / Re * (1.0 + 0.1315 * Re ** (0.82 - 0.05 * w))


def third(Re):
    return 24.0 / Re * (1.0 + 0.1935 * Re ** 0.6305)


def fourth(Re):
    w = np.log10(Re)
    return 10.0 ** (1.6435 - 1.1242 * w + 0.1558 * w ** 2)


def fifth(Re):
    w = np.log10(Re)
    return 10.0 ** (-2.4571 + 2.5558 * w - 0.9295 * w ** 2 + 0.1049 * w ** 3)


def sixth(Re):
    w = np.log10(Re)
    return 10.0 ** (-1.9181 + 0.6370 * w - 0.0636 * w ** 2)


def seventh(Re):
    w = np.log10(Re)
    return 10.0 ** (-4.3390 + 1.5809 * w - 0.1546 * w ** 2)


@pytest.mark.parametrize(
    "Re, equation",
    [
        # Each point lies just inside a documented range limit
        (0.0099, lambda Re: 24.0 / Re + 3.0 / 16.0),
        (0.0101, second),
        (19.9, second),
        (20.1, third),
        (259.0, third),
        (261.0, fourth),
        (1499.0, fourth),
        (1501.0, fifth),
        (11990.0, fifth),
        (12010.0, sixth),
        (43990.0, sixth),
        (44010.0, seventh),
        (337900.0, seventh),
        (338100.0, lambda Re: 29.78 - 5.3 * np.log10(Re)),
        (399900.0, lambda Re: 29.78 - 5.3 * np.log10(Re)),
        (400100.0, lambda Re: 0.19 * np.log10(Re) - 0.49),
    ],
)
def test_equation_used_near_range_limits(Re, equation):
    check(Re, equation(Re))


# LOOKS WRONG: C_D = 0.19 log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect 0.1 log10(Re) - 0.49, because 0.19 makes C_D jump from about 0.09 to 0.57 at Re = 400000, while 0.1 gives about 0.07 (the tests above follow the documented 0.19, so passing them does not validate it).
# LOOKS WRONG: C_D = 24/Re + 3/16 for Re < 0.01, I would expect 24/Re*(1 + 3 Re/16) = 24/Re + 4.5, because that is the Oseen correction and it nearly meets the next equation at Re = 0.01 (about 2404.5 vs 2404.56, against 2400.19 as documented).
