# generated: astra / code-visible / haaland-digits
import numpy as np
import pytest

from fluids.friction import Haaland


def test_documented_example():
    assert Haaland(1e5, 1e-4) == pytest.approx(
        0.018265053014793857, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize("Re", [4e3, 1e4, 5e4, 1e5, 1e6, 1e7, 1e8])
@pytest.mark.parametrize("eD", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2])
def test_haaland_equation(Re, eD):
    expected = (-1.8 * np.log10((eD / 3.7) ** 1.11 + 6.9 / Re)) ** -2
    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("exponent", [3, 4, 5])
@pytest.mark.parametrize("roughness_fraction", [0.25, 0.5, 0.75])
def test_exact_logarithm_cases(exponent, roughness_fraction):
    # Construct inputs so the logarithm's argument is exactly 10**(-exponent).
    argument = 10.0 ** (-exponent)
    Re = 6.9 / ((1.0 - roughness_fraction) * argument)
    eD = 3.7 * (roughness_fraction * argument) ** (1.0 / 1.11)

    assert 4e3 <= Re <= 1e8
    assert 1e-6 <= eD <= 5e-2

    expected = 1.0 / (1.8 * exponent) ** 2
    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("eD", [1e-6, 1e-4, 1e-2, 5e-2])
def test_friction_decreases_with_reynolds_number(eD):
    reynolds_numbers = np.geomspace(4e3, 1e8, 50)
    factors = np.array([Haaland(Re, eD) for Re in reynolds_numbers])
    assert np.all(np.isfinite(factors))
    assert np.all(factors > 0.0)
    assert np.all(np.diff(factors) < 0.0)


@pytest.mark.parametrize("Re", [4e3, 1e5, 1e6, 1e8])
def test_friction_increases_with_relative_roughness(Re):
    roughnesses = np.geomspace(1e-6, 5e-2, 50)
    factors = np.array([Haaland(Re, eD) for eD in roughnesses])
    assert np.all(np.isfinite(factors))
    assert np.all(factors > 0.0)
    assert np.all(np.diff(factors) > 0.0)
