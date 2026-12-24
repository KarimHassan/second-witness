import numpy as np
import pytest

from fluids.drag import Stokes


def test_documented_example():
    # 24/0.1 = 240
    assert Stokes(0.1) == pytest.approx(240.0, rel=1e-12)


@pytest.mark.parametrize(
    "Re, expected",
    [
        (0.3, 80.0),        # 24/0.3 = 80
        (0.2, 120.0),       # 24/0.2 = 120
        (0.05, 480.0),      # 24/0.05 = 480
        (0.024, 1000.0),    # 24/0.024 = 1000
        (0.01, 2400.0),     # 24/0.01 = 2400
        (0.001, 24000.0),   # 24/0.001 = 24000
        (1e-6, 2.4e7),      # 24/1e-6 = 2.4e7
        (1e-12, 2.4e13),    # 24/1e-12 = 2.4e13
    ],
)
def test_values_within_stated_range(Re, expected):
    assert Stokes(Re) == pytest.approx(expected, rel=1e-12)


def test_product_of_cd_and_re_is_24():
    # C_D = 24/Re, so C_D*Re = 24 for every Re
    for Re in np.logspace(-8, np.log10(0.3), 50):
        assert Stokes(float(Re)) * Re == pytest.approx(24.0, rel=1e-12)


def test_inverse_proportionality():
    # C_D(0.02)/C_D(0.2) = (24/0.02)/(24/0.2) = 1200/120 = 10
    assert Stokes(0.02) / Stokes(0.2) == pytest.approx(10.0, rel=1e-12)


def test_strictly_decreasing_with_re():
    values = [Stokes(float(Re)) for Re in np.linspace(0.001, 0.3, 100)]
    assert np.all(np.diff(values) < 0)


def test_returns_float():
    # 24/0.25 = 96
    result = Stokes(0.25)
    assert isinstance(result, float)
    assert result == pytest.approx(96.0, rel=1e-12)


# WORDING: "Stoke's law", it should read "Stokes' law" (the law is named after George Stokes).
