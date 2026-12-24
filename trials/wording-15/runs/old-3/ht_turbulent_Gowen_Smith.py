import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def test_documented_example():
    # f/8 = 0.0023125, sqrt = 0.048088; Re*sqrt = 4808.8; 4808.8^0.54 = 97.34
    # denominator = 4.5 + (0.155*97.34 + 20.795)*1.095445 = 43.81
    # numerator = 1e5*1.2*0.048088 = 5770.6; Nu = 131.72
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_unit_prandtl():
    # sqrt(0.08/8) = 0.1; Re*0.1 = 1000; 1000^0.54 = 10^1.62 = 41.68693835
    # denominator = 4.5 + (0.155*41.68693835 + 10)*1 = 20.96147544
    # Nu = 1e4*1*0.1 / 20.96147544 = 47.706566
    result = turbulent_Gowen_Smith(Re=1e4, Pr=1.0, fd=0.08)
    assert result == pytest.approx(47.706566, rel=1e-6)


def test_moderate_prandtl():
    # sqrt(0.02/8) = 0.05; Re*0.05 = 1000; 1000^0.54 = 41.68693835
    # denominator = 4.5 + (6.46147544 + 20)*2 = 57.42295089
    # Nu = 2e4*4*0.05 / 57.42295089 = 69.658559
    result = turbulent_Gowen_Smith(Re=2e4, Pr=4.0, fd=0.02)
    assert result == pytest.approx(69.658559, rel=1e-6)


def test_high_prandtl():
    # sqrt(0.08/8) = 0.1; Re*0.1 = 5000; 5000^0.54 = 99.413143
    # denominator = 4.5 + (0.155*99.413143 + 10)*3 = 80.727111
    # Nu = 5e4*9*0.1 / 80.727111 = 557.43355
    result = turbulent_Gowen_Smith(Re=5e4, Pr=9.0, fd=0.08)
    assert result == pytest.approx(557.43355, rel=1e-6)


@pytest.mark.parametrize(
    "Re, Pr, fd",
    [
        (1.2e4, 0.7, 0.03),
        (2.5e4, 3.0, 0.045),
        (4.0e4, 7.0, 0.06),
        (4.9e4, 14.3, 0.1),
    ],
)
def test_matches_documented_equation(Re, Pr, fd):
    # Direct evaluation of the documented equation, with fd as the Darcy factor
    s = np.sqrt(fd / 8.0)
    expected = Re * Pr * s / (
        4.5 + (0.155 * np.power(Re * s, 0.54) + np.sqrt(8.0 / fd)) * np.sqrt(Pr)
    )
    assert turbulent_Gowen_Smith(Re, Pr, fd) == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the Notes give a range of 0.0021 ≤ eD ≤ 0.095, but neither the equation nor the signature uses roughness except through fd; I would expect the source to be checked on whether the 0.54-power term takes the roughness Reynolds number (e/D)·Re·(f/8)^0.5 instead of Re·(f/8)^0.5.
# LOOKS WRONG: the example uses Re=1E5, but the stated range is 10^4 ≤ Re ≤ 5E4; I would expect an in-range example, because this one demonstrates extrapolation.
