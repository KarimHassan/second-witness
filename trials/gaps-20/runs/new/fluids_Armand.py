import numpy as np
import pytest

from fluids.two_phase_voidage import Armand

# Equation: alpha = 0.833 * alpha_h
# Homogeneous (no-slip) void fraction:
#   alpha_h = 1 / (1 + (1 - x)/x * rhog/rhol)


def test_documented_example():
    # (0.6/0.4)*(2.5/800) = 0.0046875; 0.833/1.0046875 = 0.8291135303265941
    assert Armand(0.4, 800, 2.5) == pytest.approx(0.8291135303265941, rel=1e-12)


@pytest.mark.parametrize(
    "x, rhol, rhog, expected",
    [
        # (0.5/0.5)*(1/1000) = 0.001; 0.833/1.001
        (0.5, 1000.0, 1.0, 0.833 / 1.001),
        # (0.9/0.1)*(100/900) = 1; 0.833/2 = 0.4165
        (0.1, 900.0, 100.0, 0.4165),
        # (0.2/0.8)*(50/1000) = 0.0125; 0.833/1.0125
        (0.8, 1000.0, 50.0, 0.833 / 1.0125),
        # (0.99/0.01)*(12/1200) = 0.99; 0.833/1.99
        (0.01, 1200.0, 12.0, 0.833 / 1.99),
        # (0.75/0.25)*(200/600) = 1; 0.833/2 = 0.4165
        (0.25, 600.0, 200.0, 0.4165),
    ],
)
def test_matches_equation(x, rhol, rhog, expected):
    assert Armand(x, rhol, rhog) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("x", [0.05, 0.3, 0.7, 0.95])
def test_equal_densities_give_scaled_quality(x):
    # rhog/rhol = 1, so alpha_h = 1/(1 + (1 - x)/x) = x; alpha = 0.833*x
    assert Armand(x, 500.0, 500.0) == pytest.approx(0.833 * x, rel=1e-12)


def test_all_gas():
    # x = 1: (1 - x)/x = 0, alpha_h = 1; alpha = 0.833
    assert Armand(1.0, 800.0, 2.5) == pytest.approx(0.833, rel=1e-12)


def test_depends_only_on_density_ratio():
    # both have rhog/rhol = 0.01; (0.7/0.3)*0.01 = 7/300; 0.833/(1 + 7/300)
    expected = 0.833 / (1.0 + 7.0 / 300.0)
    assert Armand(0.3, 1000.0, 10.0) == pytest.approx(expected, rel=1e-12)
    assert Armand(0.3, 500.0, 5.0) == pytest.approx(expected, rel=1e-12)


def test_ratio_to_homogeneous_over_quality_range():
    rhol, rhog = 750.0, 30.0
    for x in np.linspace(0.02, 0.98, 25):
        # alpha_h = 1/(1 + (1 - x)/x * 30/750); alpha = 0.833*alpha_h
        alpha_h = 1.0 / (1.0 + (1.0 - x) / x * rhog / rhol)
        assert Armand(float(x), rhol, rhog) == pytest.approx(0.833 * alpha_h, rel=1e-12)
