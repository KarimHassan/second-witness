import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith

# 1000**0.54 = 10**(3*0.54) = 10**1.62
POW_1000 = 41.68693834703355


@pytest.mark.parametrize(
    "Pr, expected",
    [
        # f/8 = 0.0025, sqrt = 0.05, Re*0.05 = 1000, sqrt(8/f) = 20
        # Nu = 1000*1 / (4.5 + (0.155*1000**0.54 + 20)*1)
        (1.0, 1000.0 / (4.5 + (0.155 * POW_1000 + 20.0) * 1.0)),
        # Nu = 1000*4 / (4.5 + (0.155*1000**0.54 + 20)*2)
        (4.0, 4000.0 / (4.5 + (0.155 * POW_1000 + 20.0) * 2.0)),
        # Nu = 1000*9 / (4.5 + (0.155*1000**0.54 + 20)*3)
        (9.0, 9000.0 / (4.5 + (0.155 * POW_1000 + 20.0) * 3.0)),
    ],
)
def test_hand_computed_values_across_prandtl(Pr, expected):
    assert turbulent_Gowen_Smith(Re=2e4, Pr=Pr, fd=0.02) == pytest.approx(expected, rel=1e-12)


def test_hand_computed_value_high_friction_factor():
    # f/8 = 0.01, sqrt = 0.1, Re*0.1 = 1000, sqrt(8/f) = 10
    # Nu = 1000*1 / (4.5 + 0.155*1000**0.54 + 10)
    expected = 1000.0 / (4.5 + 0.155 * POW_1000 + 10.0)
    assert turbulent_Gowen_Smith(Re=1e4, Pr=1.0, fd=0.08) == pytest.approx(expected, rel=1e-12)


def test_hand_computed_value_upper_reynolds():
    # f/8 = 0.0036, sqrt = 0.06, Re*0.06 = 3000, sqrt(8/f) = 1/0.06
    # Nu = 3000*0.7 / (4.5 + (0.155*3000**0.54 + 1/0.06)*sqrt(0.7))
    expected = 3000.0 * 0.7 / (4.5 + (0.155 * 3000.0**0.54 + 1.0 / 0.06) * np.sqrt(0.7))
    assert turbulent_Gowen_Smith(Re=5e4, Pr=0.7, fd=0.0288) == pytest.approx(expected, rel=1e-12)


def test_documented_example():
    # sqrt(0.0185/8) = 0.0480885; Re*that = 4808.85; numerator = 5770.6
    # 0.155*4808.85**0.54 = 15.09; sqrt(8/0.0185) = 20.795
    # Nu = 5770.6 / (4.5 + 35.88*1.09545) = 131.7
    assert turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185) == pytest.approx(131.72530453824106, rel=1e-10)


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 5.0, 14.3])
@pytest.mark.parametrize("fd", [0.02, 0.05, 0.1])
def test_matches_documented_equation_over_grid(Re, Pr, fd):
    # Direct transcription of the documented equation, with f the Darcy factor
    u = np.sqrt(fd / 8.0)
    expected = Re * Pr * u / (4.5 + (0.155 * (Re * u)**0.54 + np.sqrt(8.0 / fd)) * np.sqrt(Pr))
    assert turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd) == pytest.approx(expected, rel=1e-12)


# NOT SETTLED: The notes give a roughness range (0.0021 ≤ eD ≤ 0.095), but neither the equation nor the signature uses eD; should the 0.54-power term use a roughness Reynolds number, (e/D)·Re·(f/8)^0.5, as I would expect for a rough-surface correlation, or is Re·(f/8)^0.5 really what Gowen and Smith give? Check the 1968 paper.
