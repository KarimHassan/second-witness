import numpy as np
import pytest

from fluids.fittings import K_to_Cv

# Cv/Kv from the cited definitions:
#   1 US gal = 231 in^3 = 231 * 0.0254**3 m^3 = 0.003785411784 m^3
#   1 m^3/h = 1 / (0.003785411784 * 60) gal/min = 4.40286754...
#   1 psi = 0.45359237 * 9.80665 / 0.0254**2 Pa = 6894.757293168361 Pa
#   Cv/Kv = 4.40286754... * sqrt(6894.757293168361 / 1e5) = 1.1560992283536566
CV_PER_KV = 1.1560992283536566


def test_docstring_example():
    # 4e4 * sqrt(0.015**4 / 16) = 4e4 * 0.000225 / 4 = 2.25
    # 2.25 * 1.1560992283536566 = 2.601223263795727
    assert K_to_Cv(16, 0.015) == pytest.approx(2.601223263795727, rel=1e-12)


def test_unit_k_unit_diameter():
    # 4e4 * sqrt(1 / 1) = 40000; 40000 * 1.1560992283536566 = 46243.969134146264
    assert K_to_Cv(1.0, 1.0) == pytest.approx(46243.969134146264, rel=1e-12)


def test_moderate_values():
    # 4e4 * 0.1**2 / sqrt(4) = 200; 200 * 1.1560992283536566 = 231.21984567073132
    assert K_to_Cv(4.0, 0.1) == pytest.approx(231.21984567073132, rel=1e-12)


def test_k_below_one():
    # 4e4 * 0.2**2 / sqrt(0.25) = 3200; 3200 * 1.1560992283536566 = 3699.517530731701
    assert K_to_Cv(0.25, 0.2) == pytest.approx(3699.517530731701, rel=1e-12)


def test_large_k_large_diameter():
    # 4e4 * 0.5**2 / sqrt(100) = 1000; 1000 * 1.1560992283536566 = 1156.0992283536566
    assert K_to_Cv(100.0, 0.5) == pytest.approx(1156.0992283536566, rel=1e-12)


def test_conversion_factor_matches_unit_definitions():
    gallon = 231 * 0.0254**3  # m^3
    psi = 0.45359237 * 9.80665 / 0.0254**2  # Pa
    cv_per_kv = 1.0 / (gallon * 60) * np.sqrt(psi / 1e5)
    # At K=1, D=1, Kv = 4e4, so Cv = 4e4 * cv_per_kv
    assert K_to_Cv(1.0, 1.0) == pytest.approx(4e4 * cv_per_kv, rel=1e-12)


@pytest.mark.parametrize("K, D", [(0.1, 0.01), (2.5, 0.08), (50.0, 0.3), (1000.0, 2.0)])
def test_matches_documented_equation_with_rounded_factor(K, D):
    # 1.156 differs from 1.1560992283536566 by a relative 8.6e-5
    expected = 1.156 * 4e4 * np.sqrt(D**4 / K)
    assert K_to_Cv(K, D) == pytest.approx(expected, rel=1e-4)


def test_quadrupling_k_halves_cv():
    # Cv is proportional to K**-0.5, and 4**-0.5 = 0.5
    assert K_to_Cv(12.0, 0.05) == pytest.approx(0.5 * K_to_Cv(3.0, 0.05), rel=1e-12)


def test_doubling_diameter_quadruples_cv():
    # Cv is proportional to D**2, and 2**2 = 4
    assert K_to_Cv(3.0, 0.1) == pytest.approx(4.0 * K_to_Cv(3.0, 0.05), rel=1e-12)


# LOOKS WRONG: the equation's left side is "K_v", I would expect "C_v", because the factor 1.156 converts Kv to Cv and the function returns Cv.
# LOOKS WRONG: the factor 4e4 is presented without saying it is rounded, I would expect about 39985.95 for water at 1000 kg/m^3 and 1 bar, because sqrt(2*1e5/1000)*(pi/4)*3600 = 39985.95, about 0.035% lower.
# LOOKS WRONG: Cv is given units of [gallons/minute], I would expect gpm/psi^0.5 (or a stated 1 psi reference only), because a flow coefficient is flow rate divided by the square root of pressure drop per unit specific gravity.
