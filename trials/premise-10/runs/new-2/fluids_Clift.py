import numpy as np
import pytest

from fluids.drag import Clift


def test_docstring_example():
    # 24/200*(1 + 0.1935*200**0.6305) = 0.7756342422322543 (documented)
    assert Clift(200) == pytest.approx(0.7756342422322543, rel=1e-10)


@pytest.mark.parametrize(
    "Re, expected",
    [
        # 24/0.001 + 3/16 = 24000 + 0.1875
        (0.001, 24000.1875),
        # 24/0.005 + 3/16 = 4800 + 0.1875
        (0.005, 4800.1875),
    ],
)
def test_creeping_flow_range(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "Re, expected",
    [
        # log10(Re) = -1, power = 0.82 + 0.05 = 0.87
        # 240*(1 + 0.1315*10**-0.87)
        (0.1, 240.0 * (1.0 + 0.1315 * 10.0**-0.87)),
        # log10(Re) = 0, so 24*(1 + 0.1315) = 27.156
        (1.0, 27.156),
        # log10(Re) = 1, power = 0.77
        # 2.4*(1 + 0.1315*10**0.77)
        (10.0, 2.4 * (1.0 + 0.1315 * 10.0**0.77)),
    ],
)
def test_range_001_to_20(Re, expected):
    assert Clift(Re) == pytest.approx(expected, rel=1e-10)


def test_range_20_to_260():
    # 100**0.6305 = 10**1.261
    # 24/100*(1 + 0.1935*10**1.261)
    expected = 0.24 * (1.0 + 0.1935 * 10.0**1.261)
    assert Clift(100.0) == pytest.approx(expected, rel=1e-10)


def test_range_260_to_1500():
    # log10(Re) = 3
    # 1.6435 - 1.1242*3 + 0.1558*9 = 1.6435 - 3.3726 + 1.4022 = -0.3269
    assert Clift(1000.0) == pytest.approx(10.0**-0.3269, rel=1e-10)


def test_range_1500_to_12000():
    # log10(Re) = 4
    # -2.4571 + 2.5558*4 - 0.9295*16 + 0.1049*64
    # = -2.4571 + 10.2232 - 14.872 + 6.7136 = -0.3923
    assert Clift(10000.0) == pytest.approx(10.0**-0.3923, rel=1e-10)


def test_range_12000_to_44000():
    # log10(Re) = 4.5
    # -1.9181 + 0.6370*4.5 - 0.0636*20.25
    # = -1.9181 + 2.8665 - 1.2879 = -0.3395
    assert Clift(10.0**4.5) == pytest.approx(10.0**-0.3395, rel=1e-10)


def test_range_44000_to_338000():
    # log10(Re) = 5
    # -4.3390 + 1.5809*5 - 0.1546*25
    # = -4.3390 + 7.9045 - 3.8650 = -0.2995
    assert Clift(100000.0) == pytest.approx(10.0**-0.2995, rel=1e-10)


def test_range_338000_to_400000():
    # log10(Re) = 5.55
    # 29.78 - 5.3*5.55 = 29.78 - 29.415 = 0.365
    assert Clift(10.0**5.55) == pytest.approx(0.365, rel=1e-9)


def test_range_400000_to_1000000_as_documented():
    # log10(Re) = 5.8
    # 0.19*5.8 - 0.49 = 1.102 - 0.49 = 0.612
    # The 0.19 coefficient is suspect (see note below): a pass here shows
    # agreement with the docstring, not that the correlation is correct.
    assert Clift(10.0**5.8) == pytest.approx(0.612, rel=1e-9)


def test_returns_finite_positive_value_across_range():
    # Drag opposes motion, so Cd must be finite and positive for Re in range
    for Re in np.logspace(-4, 5.99, 200):
        Cd = Clift(float(Re))
        assert np.isfinite(Cd)
        assert Cd > 0.0


# LOOKS WRONG: C_D = 0.19*log10(Re) - 0.49 for 400000 < Re < 1000000, I would expect 0.1*log10(Re) - 0.49, because 0.19 makes C_D jump from about 0.089 to 0.574 at Re = 4E5, contrary to the low post-critical drag of a smooth sphere and to my recollection of Clift et al.'s table.
