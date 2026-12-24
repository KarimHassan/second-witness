import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def nusselt_from_equation(Re, Pr, fd):
    # Nu = Re Pr (f/8)^0.5 / {4.5 + [0.155 (Re (f/8)^0.5)^0.54 + (8/f)^0.5] Pr^0.5}
    root = np.sqrt(fd / 8.0)
    bracket = 0.155 * (Re * root) ** 0.54 + np.sqrt(8.0 / fd)
    return Re * Pr * root / (4.5 + bracket * np.sqrt(Pr))


def test_documented_example():
    # (f/8)^0.5 = 0.0023125^0.5 = 0.048088; Re (f/8)^0.5 = 4808.8
    # bracket = 0.155*4808.8^0.54 + 20.795 = 15.09 + 20.795 = 35.88
    # Nu = 5770.6 / (4.5 + 35.88*1.09545) = 131.73
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_hand_case_moderate_pr():
    # f/8 = 0.0025, root = 0.05, (8/f)^0.5 = 20, Re*root = 1000
    # 1000^0.54 = 10^1.62; numerator = 20000*4*0.05 = 4000; Pr^0.5 = 2
    # Nu = 4000 / (4.5 + (0.155*41.6869 + 20)*2) = 4000/57.4230 = 69.66
    expected = 4000.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 2.0)
    result = turbulent_Gowen_Smith(Re=2e4, Pr=4.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-10)


def test_hand_case_unit_pr():
    # f/8 = 0.01, root = 0.1, (8/f)^0.5 = 10, Re*root = 1000
    # numerator = 10000*1*0.1 = 1000
    # Nu = 1000 / (4.5 + 0.155*10^1.62 + 10) = 1000/20.9615 = 47.71
    expected = 1000.0 / (4.5 + 0.155 * 10**1.62 + 10.0)
    result = turbulent_Gowen_Smith(Re=1e4, Pr=1.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-10)


def test_hand_case_high_pr():
    # f/8 = 0.01, root = 0.1, (8/f)^0.5 = 10, Re*root = 5000
    # numerator = 50000*9*0.1 = 45000; Pr^0.5 = 3
    # Nu = 45000 / (4.5 + (0.155*5000^0.54 + 10)*3)
    expected = 45000.0 / (4.5 + (0.155 * 5000.0**0.54 + 10.0) * 3.0)
    result = turbulent_Gowen_Smith(Re=5e4, Pr=9.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 3.0, 14.3])
@pytest.mark.parametrize("fd", [0.025, 0.05, 0.1])
def test_matches_equation_over_range(Re, Pr, fd):
    # Expected value is the documented equation, evaluated term by term above
    result = turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd)
    assert result == pytest.approx(nusselt_from_equation(Re, Pr, fd), rel=1e-10)


# LOOKS WRONG: the example uses Re=1E5, I would expect a value within the stated range, because the Notes limit Re to 1E4 through 5E4.
# LOOKS WRONG: the Notes give 0.0021 ≤ eD ≤ 0.095, I would expect smooth pipes (eD near 0) to be covered too, because the cited paper's title says "Smooth and Rough Surfaces".

# WORDING: "in pipe", and the correction is "in a pipe".
