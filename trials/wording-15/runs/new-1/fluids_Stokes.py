import numpy as np
import pytest

from fluids.drag import Stokes


def test_documented_example():
    # 24 / 0.1 = 240
    assert Stokes(0.1) == pytest.approx(240.0, rel=1e-12)


def test_unit_reynolds_number():
    # 24 / 1 = 24 (outside the stated range, but fixes the constant in the equation)
    assert Stokes(1.0) == pytest.approx(24.0, rel=1e-12)


@pytest.mark.parametrize(
    "Re, expected",
    [
        (0.3, 80.0),  # 24 / 0.3 = 80
        (0.25, 96.0),  # 24 / 0.25 = 96
        (0.2, 120.0),  # 24 / 0.2 = 120
        (0.05, 480.0),  # 24 / 0.05 = 480
        (0.01, 2400.0),  # 24 / 0.01 = 2400
        (0.001, 24000.0),  # 24 / 0.001 = 24000
        (1e-6, 2.4e7),  # 24 / 1e-6 = 24,000,000
        (1e-10, 2.4e11),  # 24 / 1e-10 = 240,000,000,000
    ],
)
def test_values_from_equation(Re, expected):
    assert Stokes(Re) == pytest.approx(expected, rel=1e-12)


def test_product_of_drag_coefficient_and_reynolds_is_24():
    # C_D = 24/Re, so C_D * Re = 24 for every Re
    for Re in np.logspace(-8, np.log10(0.3), 50):
        Re = float(Re)
        assert Stokes(Re) * Re == pytest.approx(24.0, rel=1e-12)


def test_inverse_proportionality():
    # Doubling Re halves C_D: (24 / 0.1) / (24 / 0.2) = 240 / 120 = 2
    assert Stokes(0.1) / Stokes(0.2) == pytest.approx(2.0, rel=1e-12)


def test_integer_input():
    # 24 / 5 = 4.8 (checks that no integer division occurs)
    assert Stokes(5) == pytest.approx(4.8, rel=1e-12)


# WORDING: "Stoke's law" should be "Stokes' law" (or "Stokes's law"), since the name is Stokes.
