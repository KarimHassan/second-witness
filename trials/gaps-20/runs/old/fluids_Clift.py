import numpy as np
import pytest

from fluids.drag import Clift


def test_creeping_flow_leading_term():
    # Re = 1e-5: 24/1e-5 = 2.4e6. The constant correction (3/16 or 4.5)
    # changes this by less than 2e-6 relative, so the test holds for either.
    assert Clift(1e-5) == pytest.approx(2.4e6, rel=1e-5)


def test_low_re_branch_at_0_1():
    # w = -1, exponent = 0.82 - 0.05*(-1) = 0.87
    # 240*(1 + 0.1315*0.1**0.87) = 240*(1 + 0.1315*0.134896) ~ 244.257
    expected = 240.0 * (1.0 + 0.1315 * 0.1**0.87)
    assert Clift(0.1) == pytest.approx(expected, rel=1e-10)


def test_low_re_branch_at_1():
    # w = 0: 24*(1 + 0.1315*1) = 27.156
    assert Clift(1.0) == pytest.approx(27.156, rel=1e-10)


def test_low_re_branch_at_10():
    # w = 1, exponent = 0.77
    # 2.4*(1 + 0.1315*10**0.77) = 2.4*(1 + 0.1315*5.888437) ~ 4.25839
    expected = 2.4 * (1.0 + 0.1315 * 10.0**0.77)
    assert Clift(10.0) == pytest.approx(expected, rel=1e-10)


def test_intermediate_branch_at_100():
    # 0.24*(1 + 0.1935*100**0.6305) = 0.24*(1 + 0.1935*10**1.261) ~ 1.08702
    expected = 0.24 * (1.0 + 0.1935 * 10.0**1.261)
    assert Clift(100.0) == pytest.approx(expected, rel=1e-10)


def test_documented_example_at_200():
    # 0.12*(1 + 0.1935*200**0.6305) ~ 0.775634
    expected = 0.12 * (1.0 + 0.1935 * 200.0**0.6305)
    assert Clift(200.0) == pytest.approx(expected, rel=1e-10)


def test_branch_260_to_1500():
    # w = 3: 1.6435 - 1.1242*3 + 0.1558*9 = -0.3269; 10**-0.3269 ~ 0.4711
    assert Clift(1000.0) == pytest.approx(10.0**-0.3269, rel=1e-10)


def test_branch_1500_to_12000():
    # w = 4: -2.4571 + 2.5558*4 - 0.9295*16 + 0.1049*64
    # = -2.4571 + 10.2232 - 14.8720 + 6.7136 = -0.3923; 10**-0.3923 ~ 0.4052
    assert Clift(10000.0) == pytest.approx(10.0**-0.3923, rel=1e-10)


def test_branch_12000_to_44000():
    # w = log10(20000) = 4.301030
    # -1.9181 + 0.6370*w - 0.0636*w**2 ~ -0.354892; 10**that ~ 0.4417
    w = np.log10(20000.0)
    expected = 10.0 ** (-1.9181 + 0.6370 * w - 0.0636 * w**2)
    assert Clift(20000.0) == pytest.approx(expected, rel=1e-10)


def test_branch_44000_to_338000():
    # w = 5: -4.3390 + 1.5809*5 - 0.1546*25 = -0.2995; 10**-0.2995 ~ 0.5017
    assert Clift(100000.0) == pytest.approx(10.0**-0.2995, rel=1e-10)


def test_branch_338000_to_400000():
    # w = log10(370000) = 5.568202; 29.78 - 5.3*w ~ 0.26853
    expected = 29.78 - 5.3 * np.log10(370000.0)
    assert Clift(370000.0) == pytest.approx(expected, rel=1e-10)


# NOT SETTLED: For 4e5 < Re < 1e6, `0.19*log10(Re) - 0.49` jumps from about 0.09 to 0.57 at Re = 4e5 and reaches 0.65 at 1e6, which looks wrong after the drag crisis; I would expect `0.1*log10(Re) - 0.49` (about 0.07 to 0.11), so can you check the coefficient against Clift et al.?
# NOT SETTLED: For Re < 0.01, `24/Re + 3/16` differs from the Oseen form `24/Re*(1 + 3*Re/16) = 24/Re + 4.5`, which nearly matches the next branch at Re = 0.01; I would expect the latter, so which is intended?
# NOT SETTLED: The strict inequalities leave Re = 0.01, 20, 260, 1500, 12000, 44000, 338000 and 400000 unassigned, so which branch applies at each of these values?
# NOT SETTLED: The range is given as Re <= 1e6, but Re = 1e6 is outside the last strict inequality and behaviour above it is unstated, so should larger Re extrapolate or raise an error?
