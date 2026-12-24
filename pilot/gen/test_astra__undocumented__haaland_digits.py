# generated: astra / undocumented / haaland-digits
import numpy as np
import pytest

from fluids.friction import Haaland


@pytest.mark.parametrize(
    "Re, eD",
    [
        (4.0e3, 0.0),
        (1.0e4, 0.0),
        (1.0e5, 0.0),
        (1.0e6, 0.0),
        (1.0e8, 0.0),
        (4.0e3, 1.0e-5),
        (1.0e4, 1.0e-4),
        (1.0e5, 1.0e-4),
        (1.0e5, 1.0e-3),
        (1.0e6, 1.0e-2),
        (1.0e7, 2.0e-2),
        (1.0e8, 5.0e-2),
    ],
)
def test_haaland_darcy_friction_factor(Re, eD):
    # Haaland's correlation for the Darcy friction factor.
    argument = (eD / 3.7) ** 1.11 + 6.9 / Re
    inverse_sqrt_f = -1.8 * np.log(argument) / np.log(10.0)
    expected = inverse_sqrt_f ** -2
    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("exponent", [3, 4, 5, 6, 7])
def test_haaland_smooth_pipe_exact_logarithm(exponent):
    # Choose Re so that the logarithm's argument is exactly 10**(-exponent).
    Re = 6.9 * 10**exponent
    expected = 1.0 / (1.8 * exponent) ** 2
    assert Haaland(Re, 0.0) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "Re, exponent",
    [
        (1.0e4, 2),
        (1.0e5, 3),
        (1.0e6, 4),
        (1.0e7, 5),
        (1.0e8, 6),
    ],
)
def test_haaland_rough_pipe_exact_logarithm(Re, exponent):
    # Solve the published correlation for roughness at a known friction factor.
    eD = 3.7 * (10.0 ** (-exponent) - 6.9 / Re) ** (1.0 / 1.11)
    expected = 1.0 / (1.8 * exponent) ** 2
    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-12, abs=0.0)
