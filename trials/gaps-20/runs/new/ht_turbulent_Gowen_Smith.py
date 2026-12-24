import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def test_documented_example():
    # f/8 = 0.0023125, sqrt = 0.0480885; Re*sqrt = 4808.85
    # 0.155*4808.85**0.54 = 15.09; sqrt(8/f) = 20.80; sum = 35.88
    # denominator = 4.5 + 35.88*sqrt(1.2) = 43.81
    # numerator = 1e5*1.2*0.0480885 = 5770.6; Nu = 131.7
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_unit_prandtl():
    # f/8 = 0.0025, sqrt = 0.05, sqrt(8/f) = 20; Re*sqrt = 1000
    # 1000**0.54 = 10**1.62
    # Nu = 2e4*1*0.05 / (4.5 + (0.155*10**1.62 + 20)*1) = about 32.30
    expected = 1000.0 / (4.5 + (0.155 * 10**1.62 + 20.0))
    result = turbulent_Gowen_Smith(Re=2e4, Pr=1.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-12)


def test_prandtl_four():
    # Re*sqrt(f/8) = 2e4*0.05 = 1000; sqrt(Pr) = 2
    # Nu = 2e4*4*0.05 / (4.5 + (0.155*10**1.62 + 20)*2) = about 69.66
    expected = 4000.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 2.0)
    result = turbulent_Gowen_Smith(Re=2e4, Pr=4.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-12)


def test_rough_pipe_friction_factor():
    # f/8 = 0.01, sqrt = 0.1, sqrt(8/f) = 10; Re*sqrt = 1000
    # sqrt(Pr) = 3
    # Nu = 1e4*9*0.1 / (4.5 + (0.155*10**1.62 + 10)*3)
    expected = 9000.0 / (4.5 + (0.155 * 10**1.62 + 10.0) * 3.0)
    result = turbulent_Gowen_Smith(Re=1e4, Pr=9.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 3.0, 14.3])
@pytest.mark.parametrize("fd", [0.025, 0.05, 0.09])
def test_matches_documented_equation_over_range(Re, Pr, fd):
    # Direct transcription of the documented equation:
    # u = sqrt(f/8); Nu = Re*Pr*u / (4.5 + (0.155*(Re*u)**0.54 + 1/u)*sqrt(Pr))
    u = np.sqrt(fd / 8.0)
    expected = Re * Pr * u / (4.5 + (0.155 * (Re * u)**0.54 + 1.0 / u) * np.sqrt(Pr))
    result = turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd)
    assert result == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the example uses Re=1E5, I would expect a value within the stated range, because the Notes limit the method to 10^4 ≤ Re ≤ 5E4.
