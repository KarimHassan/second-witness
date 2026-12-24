import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith

# 1000**0.54 = 10**(3*0.54) = 10**1.62
X1000 = 10.0**1.62


def test_documented_example():
    # f/8 = 0.0023125, sqrt = 0.048088; Re*sqrt = 4808.8
    # Nu = 4808.8*1.2 / (4.5 + (0.155*4808.8**0.54 + 20.795)*1.2**0.5)
    #    = 5770.6 / 43.81 = 131.7
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_unit_prandtl():
    # fd=0.08: (f/8)**0.5 = 0.1, (8/f)**0.5 = 10, Re*0.1 = 1000
    # Nu = 1000*1 / (4.5 + (0.155*10**1.62 + 10)*1)
    expected = 1000.0 / (4.5 + (0.155 * X1000 + 10.0))
    result = turbulent_Gowen_Smith(Re=1e4, Pr=1.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-12)


def test_prandtl_four():
    # Re*(f/8)**0.5 = 1000, Pr**0.5 = 2
    # Nu = 1000*4 / (4.5 + (0.155*10**1.62 + 10)*2)
    expected = 4000.0 / (4.5 + (0.155 * X1000 + 10.0) * 2.0)
    result = turbulent_Gowen_Smith(Re=1e4, Pr=4.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-12)


def test_darcy_friction_factor_convention():
    # fd=0.02: (f/8)**0.5 = 0.05, (8/f)**0.5 = 20, Re*0.05 = 1000, Pr**0.5 = 3
    # Nu = 1000*9 / (4.5 + (0.155*10**1.62 + 20)*3)
    expected = 9000.0 / (4.5 + (0.155 * X1000 + 20.0) * 3.0)
    result = turbulent_Gowen_Smith(Re=2e4, Pr=9.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-12)


def test_upper_reynolds_number():
    # fd=0.08: Re*(f/8)**0.5 = 5e4*0.1 = 5000, Pr**0.5 = 1.5
    # Nu = 5000*2.25 / (4.5 + (0.155*5000**0.54 + 10)*1.5)
    expected = 11250.0 / (4.5 + (0.155 * 5000.0**0.54 + 10.0) * 1.5)
    result = turbulent_Gowen_Smith(Re=5e4, Pr=2.25, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Re, Pr, fd", [
    (1e4, 0.7, 0.03),
    (2.5e4, 5.0, 0.045),
    (4e4, 14.3, 0.1),
])
def test_matches_documented_equation(Re, Pr, fd):
    # Nu = Re*Pr*(fd/8)**0.5 /
    #      (4.5 + (0.155*(Re*(fd/8)**0.5)**0.54 + (8/fd)**0.5) * Pr**0.5)
    root = np.sqrt(fd / 8.0)
    expected = Re * Pr * root / (
        4.5 + (0.155 * np.power(Re * root, 0.54) + 1.0 / root) * np.sqrt(Pr)
    )
    result = turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd)
    assert result == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the roughness term is 0.155*(Re*(f/8)^0.5)^0.54 with no e/D, I would expect a roughness Reynolds number (e/D)*Re*(f/8)^0.5, because the source covers rough surfaces and the Notes give an e/D range that no input represents; check against the paper.
# LOOKS WRONG: the example uses Re=1E5, I would expect a value within the Notes' range 10^4 to 5E4, because the example is otherwise an extrapolation.
