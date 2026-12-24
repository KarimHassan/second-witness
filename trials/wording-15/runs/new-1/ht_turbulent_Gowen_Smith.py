import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith

RTOL = 1e-10


def test_documented_example():
    # f/8 = 0.0023125; sqrt = 0.0480885; Re*sqrt = 4808.85
    # 0.155*4808.85**0.54 = 15.088; (8/f)**0.5 = 20.795; sum = 35.883
    # denom = 4.5 + 35.883*1.2**0.5 = 43.808
    # Nu = 1e5*1.2*0.0480885/43.808 = 131.725
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=RTOL)


@pytest.mark.parametrize("Pr, expected", [
    # fd = 0.08: (f/8)**0.5 = 0.1, (8/f)**0.5 = 10, Re*0.1 = 1000
    # 1000**0.54 = 10**1.62; bracket = 0.155*10**1.62 + 10 = 16.46148
    # Pr=1: 1e4*1*0.1 / (4.5 + bracket*1) = 1000/20.96148 = 47.707
    (1.0, 1000.0/(4.5 + (0.155*10**1.62 + 10.0)*1.0)),
    # Pr=4: 4000/(4.5 + 16.46148*2) = 4000/37.42295 = 106.886
    (4.0, 4000.0/(4.5 + (0.155*10**1.62 + 10.0)*2.0)),
    # Pr=9: 9000/(4.5 + 16.46148*3) = 9000/53.88443 = 167.024
    (9.0, 9000.0/(4.5 + (0.155*10**1.62 + 10.0)*3.0)),
])
def test_hand_reduced_values_for_several_prandtl_numbers(Pr, expected):
    result = turbulent_Gowen_Smith(Re=1e4, Pr=Pr, fd=0.08)
    assert result == pytest.approx(expected, rel=RTOL)


def test_darcy_friction_factor_convention():
    # fd = 0.02: (fd/8)**0.5 = 0.05, (8/fd)**0.5 = 20, Re*0.05 = 1000
    # denom = 4.5 + 0.155*10**1.62 + 20 = 30.96148
    # Nu = 2e4*1*0.05/30.96148 = 32.298
    expected = 1000.0/(4.5 + 0.155*10**1.62 + 20.0)
    result = turbulent_Gowen_Smith(Re=2e4, Pr=1.0, fd=0.02)
    assert result == pytest.approx(expected, rel=RTOL)


def test_low_prandtl_end_of_range():
    # fd = 0.08, Re = 5e4: Re*(f/8)**0.5 = 5000
    # bracket = 0.155*5000**0.54 + 10 = about 25.41
    # denom = 4.5 + 25.41*0.7**0.5 = about 25.76
    # Nu = 5e4*0.7*0.1/denom = 3500/denom = about 135.9
    expected = 3500.0/(4.5 + (0.155*5000.0**0.54 + 10.0)*np.sqrt(0.7))
    result = turbulent_Gowen_Smith(Re=5e4, Pr=0.7, fd=0.08)
    assert result == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 3.0, 14.3])
@pytest.mark.parametrize("fd", [0.025, 0.05, 0.1])
def test_matches_documented_equation_over_range(Re, Pr, fd):
    # Direct evaluation of the documented equation:
    # Nu = Re*Pr*(f/8)**0.5 /
    #      (4.5 + (0.155*(Re*(f/8)**0.5)**0.54 + (8/f)**0.5)*Pr**0.5)
    s = np.sqrt(fd/8.0)
    expected = Re*Pr*s/(4.5 + (0.155*(Re*s)**0.54 + 1.0/s)*np.sqrt(Pr))
    result = turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd)
    assert result == pytest.approx(expected, rel=RTOL)


# LOOKS WRONG: the example uses Re=1E5, but the Notes limit the method to 10^4 ≤ Re ≤ 5E4; I would expect an example inside that range or a wider stated range, since the example shows an extrapolation as normal use.
