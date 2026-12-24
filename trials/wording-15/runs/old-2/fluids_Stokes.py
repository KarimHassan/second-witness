import numpy as np
import pytest

from fluids.drag import Stokes


def test_docstring_example():
    # 24 / 0.1 = 240
    assert Stokes(0.1) == pytest.approx(240.0, rel=1e-12)


@pytest.mark.parametrize(
    "Re, expected",
    [
        (0.3, 80.0),        # 24 / 0.3 = 80
        (0.25, 96.0),       # 24 / 0.25 = 96
        (0.2, 120.0),       # 24 / 0.2 = 120
        (0.05, 480.0),      # 24 / 0.05 = 480
        (0.024, 1000.0),    # 24 / 0.024 = 1000
        (0.01, 2400.0),     # 24 / 0.01 = 2400
        (0.001, 24000.0),   # 24 / 0.001 = 24000
        (1e-6, 2.4e7),      # 24 / 1e-6 = 24,000,000
        (1e-12, 2.4e13),    # 24 / 1e-12 = 2.4e13
    ],
)
def test_matches_24_over_re(Re, expected):
    assert Stokes(Re) == pytest.approx(expected, rel=1e-12)


def test_product_of_cd_and_re_is_24():
    # C_D = 24/Re, so C_D * Re = 24 throughout the range
    for Re in np.logspace(-8, np.log10(0.3), 50):
        assert Stokes(float(Re)) * float(Re) == pytest.approx(24.0, rel=1e-12)


def test_doubling_re_halves_cd():
    # 24 / 0.02 = 1200 and 24 / 0.04 = 600, ratio = 2
    assert Stokes(0.02) / Stokes(0.04) == pytest.approx(2.0, rel=1e-12)


def test_numpy_float_input():
    # 24 / 0.125 = 192
    assert Stokes(np.float64(0.125)) == pytest.approx(192.0, rel=1e-12)
