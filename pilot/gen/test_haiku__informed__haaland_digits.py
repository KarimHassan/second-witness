# generated: haiku / informed / haaland-digits
import numpy as np
import pytest

from fluids.friction import Haaland

# Documented equation (Haaland 1983, as cited in the function docstring):
#     f_f = (-1.8 * log10[(eD/3.7)**1.11 + 6.9/Re])**-2
# The implementation under test uses 9.6/Re where the documented equation has 6.9/Re.
# These tests encode the documented constant, so they are expected to fail on the
# current implementation.


def _documented_equation(Re, eD):
    s = (eD / 3.7) ** 1.11 + 6.9 / Re
    return (-1.8 * np.log10(s)) ** -2.0


def test_clean_point_eD_zero_Re_69000():
    # eD = 0 -> (eD/3.7)**1.11 = 0
    # 6.9/69000 = 1e-4 -> log10(1e-4) = -4
    # -1.8 * (-4) = 7.2 -> 7.2**-2 = 1/51.84 = 0.01929012345679...
    expected = 1.0 / 51.84
    assert Haaland(69000.0, 0.0) == pytest.approx(expected, rel=1e-12)


def test_hand_computed_point_Re_1e5_eD_1e-4():
    # eD/3.7 = 1e-4/3.7 = 2.7027e-5
    # ln(2.7027e-5) = -10.51867; *1.11 = -11.67573; exp -> 8.497e-6
    # 6.9/1e5 = 6.9e-5
    # s = 6.9e-5 + 0.8497e-5 = 7.7497e-5
    # log10(7.7497e-5) = -4.11077
    # -1.8 * (-4.11077) = 7.39939
    # 7.39939**-2 = 1/54.7510 = 0.0182649 ~ 0.018265
    assert Haaland(1e5, 1e-4) == pytest.approx(0.018265, rel=1e-4)


@pytest.mark.parametrize(
    "Re, eD",
    [
        (4e3, 1e-6),
        (4e3, 5e-2),
        (1e5, 1e-4),
        (1e6, 1e-3),
        (1e8, 5e-2),
    ],
)
def test_matches_documented_equation_over_range(Re, eD):
    # Reference value computed directly from the documented equation:
    # s = (eD/3.7)**1.11 + 6.9/Re; f = (-1.8*log10(s))**-2
    expected = _documented_equation(Re, eD)
    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-9)


def test_friction_factor_decreases_with_Reynolds_number():
    # Fixed eD = 1e-4; Haaland's f decreases monotonically with Re in turbulent flow.
    Res = [4e3, 1e5, 1e6, 1e7]
    values = [Haaland(Re, 1e-4) for Re in Res]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_friction_factor_increases_with_relative_roughness():
    # Fixed Re = 1e5; f increases monotonically with eD.
    eDs = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    values = [Haaland(1e5, eD) for eD in eDs]
    assert all(a < b for a, b in zip(values, values[1:]))


def test_returns_positive_finite_float():
    value = Haaland(1e5, 1e-4)
    assert isinstance(value, float)
    assert np.isfinite(value)
    assert value > 0.0
