import numpy as np
import pytest

from fluids.fittings import K_to_Cv

# Exact Kv -> Cv factor quoted in the Notes, times the 4e4 in the equation:
# 1.1560992283536566 * 40000 = 46243.969134146264
C = 46243.969134146264


@pytest.mark.parametrize(
    "K, D, expected",
    [
        # C * sqrt(1**4 / 1) = C * 1
        (1.0, 1.0, 46243.969134146264),
        # C * 0.015**2 / sqrt(16) = C * 0.000225 / 4
        (16.0, 0.015, 2.601223263795727),
        # C * 0.1**2 / sqrt(4) = C * 0.005
        (4.0, 0.1, 231.21984567073132),
        # C * 0.2**2 / sqrt(0.25) = C * 0.08
        (0.25, 0.2, 3699.5175307317011),
        # C * 0.5**2 / sqrt(100) = C * 0.025
        (100.0, 0.5, 1156.0992283536566),
    ],
)
def test_hand_computed_values(K, D, expected):
    assert K_to_Cv(K, D) == pytest.approx(expected, rel=1e-12)


def test_non_square_loss_coefficient():
    # C * 0.3**2 / sqrt(2) = 46243.969134146264 * 0.09 / 1.4142135623730951
    expected = 46243.969134146264 * 0.09 / 1.4142135623730951
    assert K_to_Cv(2.0, 0.3) == pytest.approx(expected, rel=1e-12)


def test_conversion_factor_follows_from_unit_definitions():
    gallon = 231 * 0.0254**3  # US gallon, m^3
    psi = 0.45359237 * 9.80665 / 0.0254**2  # lbf/in^2, Pa
    # (m^3/h -> gal/min) * sqrt(1 psi / 1 bar)
    factor = 1.0 / (60 * gallon) * np.sqrt(psi / 1e5)
    # At K=1, D=1 the equation gives factor * 4e4
    assert K_to_Cv(1.0, 1.0) == pytest.approx(factor * 4e4, rel=1e-10)


def test_documented_rounded_equation():
    # 1.156 * 4e4 * sqrt(0.1**4 / 4) = 46240 * 0.005 = 231.2
    # rel=1e-4 covers the documented rounding of 1.1560992... to 1.156
    assert K_to_Cv(4.0, 0.1) == pytest.approx(231.2, rel=1e-4)


def test_scales_with_diameter_squared():
    # (2D)**2 / D**2 = 4
    assert K_to_Cv(5.0, 0.2) == pytest.approx(4 * K_to_Cv(5.0, 0.1), rel=1e-12)


def test_scales_with_inverse_root_of_K():
    # sqrt(K / (4K)) = 1/2
    assert K_to_Cv(20.0, 0.1) == pytest.approx(0.5 * K_to_Cv(5.0, 0.1), rel=1e-12)


# NOT SETTLED: The equation uses 4e4, but SI units with water at 1000 kg/m^3 and 1 bar give 3600*pi/4*sqrt(200) = 39985.9 (about 0.035% lower); is the rounded 4e4 intended? These tests assume it is, as documented.
# NOT SETTLED: The equation shows 1.156, while the Notes and example imply 1.1560992283536566 is used; which is normative? These tests take the unrounded factor for tight tolerances.
# NOT SETTLED: For K = 0 the equation diverges; should the function raise an error or return infinity?
