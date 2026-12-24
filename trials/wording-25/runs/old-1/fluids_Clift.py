import numpy as np
import pytest

from fluids.drag import Clift


def check(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Re", [1e-4, 0.001, 0.009])
def test_creeping_flow_range(Re):
    # C_D = 24/Re + 3/16; e.g. Re=0.001: 24000 + 0.1875 = 24000.1875
    check(Re, 24.0 / Re + 3.0 / 16.0)


@pytest.mark.parametrize("Re", [0.011, 0.1, 1.0, 10.0, 19.9])
def test_range_0p01_to_20(Re):
    # C_D = 24/Re*(1 + 0.1315*Re^(0.82 - 0.05*log10(Re)))
    # e.g. Re=1: 24*(1 + 0.1315) = 27.156
    check(Re, 24.0 / Re * (1.0 + 0.1315 * Re ** (0.82 - 0.05 * np.log10(Re))))


def test_value_at_re_1():
    # 24/1*(1 + 0.1315*1^0.82) = 24*1.1315 = 27.156
    check(1.0, 27.156)


@pytest.mark.parametrize("Re", [20.1, 100.0, 200.0, 259.0])
def test_range_20_to_260(Re):
    # C_D = 24/Re*(1 + 0.1935*Re^0.6305)
    check(Re, 24.0 / Re * (1.0 + 0.1935 * Re ** 0.6305))


def test_documented_example():
    # Re=200: 24/200*(1 + 0.1935*200^0.6305) = 0.7756342422322543
    check(200.0, 0.7756342422322543)


@pytest.mark.parametrize("Re", [261.0, 1000.0, 1499.0])
def test_range_260_to_1500(Re):
    # w = log10(Re); C_D = 10^(1.6435 - 1.1242w + 0.1558w^2)
    w = np.log10(Re)
    check(Re, 10.0 ** (1.6435 - 1.1242 * w + 0.1558 * w ** 2))


def test_value_at_re_1000():
    # w=3: 1.6435 - 3.3726 + 1.4022 = -0.3269
    check(1000.0, 10.0 ** -0.3269)


@pytest.mark.parametrize("Re", [1501.0, 5000.0, 11999.0])
def test_range_1500_to_12000(Re):
    # C_D = 10^(-2.4571 + 2.5558w - 0.9295w^2 + 0.1049w^3)
    w = np.log10(Re)
    check(Re, 10.0 ** (-2.4571 + 2.5558 * w - 0.9295 * w ** 2 + 0.1049 * w ** 3))


@pytest.mark.parametrize("Re", [12001.0, 20000.0, 43999.0])
def test_range_12000_to_44000(Re):
    # C_D = 10^(-1.9181 + 0.6370w - 0.0636w^2)
    w = np.log10(Re)
    check(Re, 10.0 ** (-1.9181 + 0.6370 * w - 0.0636 * w ** 2))


@pytest.mark.parametrize("Re", [44001.0, 100000.0, 337999.0])
def test_range_44000_to_338000(Re):
    # C_D = 10^(-4.3390 + 1.5809w - 0.1546w^2)
    w = np.log10(Re)
    check(Re, 10.0 ** (-4.3390 + 1.5809 * w - 0.1546 * w ** 2))


def test_value_at_re_100000():
    # w=5: -4.3390 + 7.9045 - 3.8650 = -0.2995
    check(100000.0, 10.0 ** -0.2995)


@pytest.mark.parametrize("Re", [338001.0, 370000.0, 399999.0])
def test_range_338000_to_400000(Re):
    # C_D = 29.78 - 5.3*log10(Re)
    check(Re, 29.78 - 5.3 * np.log10(Re))


@pytest.mark.parametrize("Re", [400001.0, 600000.0, 999999.0])
def test_range_400000_to_1000000(Re):
    # C_D = 0.19*log10(Re) - 0.49, as documented (see note below)
    check(Re, 0.19 * np.log10(Re) - 0.49)


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1e6, I would expect 0.1*log10(Re) - 0.49 (Clift et al., from memory, check the source table), because the documented form jumps from about 0.09 to 0.57 at Re = 4e5, which is inconsistent with the drag crisis.
