import numpy as np
import pytest

from fluids.drag import Stokes


def test_documented_example():
    # 24 / 0.1 = 240
    assert Stokes(0.1) == pytest.approx(240.0, rel=1e-12)


@pytest.mark.parametrize(
    "Re, expected",
    [
        (0.3, 80.0),           # 24 / 0.3 = 80
        (0.24, 100.0),         # 24 / 0.24 = 100
        (0.2, 120.0),          # 24 / 0.2 = 120
        (0.05, 480.0),         # 24 / 0.05 = 480
        (0.01, 2400.0),        # 24 / 0.01 = 2400
        (0.001, 24000.0),      # 24 / 0.001 = 24000
        (1e-6, 2.4e7),         # 24 / 1e-6 = 24000000
        (1e-12, 2.4e13),       # 24 / 1e-12 = 24000000000000
    ],
)
def test_values_within_stated_range(Re, expected):
    assert Stokes(Re) == pytest.approx(expected, rel=1e-12)


def test_product_of_cd_and_re_is_24():
    # C_D = 24/Re, so C_D * Re = 24 for every Re in range
    for Re in np.logspace(-8, np.log10(0.3), 50):
        Re = float(Re)
        assert Stokes(Re) * Re == pytest.approx(24.0, rel=1e-12)


def test_inverse_proportionality():
    # Halving Re doubles C_D: (24 / 0.05) / (24 / 0.1) = 480 / 240 = 2
    assert Stokes(0.05) / Stokes(0.1) == pytest.approx(2.0, rel=1e-12)


def test_integer_like_small_fraction():
    # 24 / 0.125 = 192
    assert Stokes(0.125) == pytest.approx(192.0, rel=1e-12)


def test_returns_float():
    # The documented return type is float
    assert isinstance(Stokes(0.1), float)
