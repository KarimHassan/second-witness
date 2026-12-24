import numpy as np
import pytest

from fluids.drag import Stokes


def test_docstring_example():
    # 24 / 0.1 = 240
    assert Stokes(0.1) == pytest.approx(240.0, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "Re, expected",
    [
        (0.3, 80.0),  # 24 / 0.3 = 80
        (0.25, 96.0),  # 24 / 0.25 = 96
        (0.2, 120.0),  # 24 / 0.2 = 120
        (0.125, 192.0),  # 24 / 0.125 = 192
        (0.05, 480.0),  # 24 / 0.05 = 480
        (0.01, 2400.0),  # 24 / 0.01 = 2400
        (0.001, 24000.0),  # 24 / 0.001 = 24000
        (1e-6, 2.4e7),  # 24 / 1e-6 = 2.4e7
        (1e-12, 2.4e13),  # 24 / 1e-12 = 2.4e13
    ],
)
def test_values_in_stated_range(Re, expected):
    assert Stokes(Re) == pytest.approx(expected, rel=1e-12, abs=0)


def test_product_with_reynolds_number_is_24():
    # C_D = 24/Re, so C_D * Re = 24 for every Re
    for Re in np.logspace(-8, np.log10(0.3), 50):
        Re = float(Re)
        assert Stokes(Re) * Re == pytest.approx(24.0, rel=1e-12, abs=0)


def test_inverse_proportionality():
    # Halving Re doubles C_D: (24/0.05) / (24/0.1) = 480 / 240 = 2
    assert Stokes(0.05) / Stokes(0.1) == pytest.approx(2.0, rel=1e-12, abs=0)


def test_reproduces_stokes_drag_force():
    # Water-like fluid and a small sphere
    rho = 1000.0  # kg/m^3
    mu = 1e-3  # Pa*s
    d = 1e-5  # m
    V = 1e-3  # m/s
    Re = rho * V * d / mu  # 1000 * 1e-3 * 1e-5 / 1e-3 = 0.01
    # F = C_D * (1/2) * rho * V^2 * (pi * d^2 / 4)
    force = Stokes(Re) * 0.5 * rho * V**2 * np.pi * d**2 / 4.0
    # Stokes' law: F = 3 * pi * mu * d * V = 3 * pi * 1e-11 N
    assert force == pytest.approx(3.0 * np.pi * 1e-11, rel=1e-12, abs=0)


def test_returns_float():
    # 24 / 0.1 = 240, returned as a float
    assert isinstance(Stokes(0.1), float)


# WORDING: "Stoke's law" is misspelled, and it should read "Stokes' law".
