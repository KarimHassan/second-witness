import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith

# Equation under test, with fd the Darcy friction factor:
#   Nu = Re*Pr*(fd/8)**0.5 / (4.5 + [0.155*(Re*(fd/8)**0.5)**0.54 + (8/fd)**0.5]*Pr**0.5)

RTOL = 1e-10


def test_documented_example():
    # f/8 = 0.0023125, sqrt = 0.0480885; Re*sqrt = 4808.85; ^0.54 = 97.34
    # 0.155*97.34 = 15.088; sqrt(8/f) = 20.795; sum = 35.883
    # Nu = 5770.6/(4.5 + 35.883*1.09545) = 131.725
    assert turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185) == pytest.approx(
        131.72530453824106, rel=RTOL
    )


def test_unit_prandtl():
    # fd = 0.08: sqrt(fd/8) = 0.1, sqrt(8/fd) = 10; Re*0.1 = 1000
    # 1000**0.54 = 10**1.62
    # Nu = 1000/(4.5 + (0.155*10**1.62 + 10)*1) = 1000/20.961475 = 47.7066
    expected = 1000.0 / (4.5 + (0.155 * 10**1.62 + 10.0))
    assert turbulent_Gowen_Smith(Re=1e4, Pr=1.0, fd=0.08) == pytest.approx(
        expected, rel=RTOL
    )


def test_prandtl_four():
    # Re*Pr*0.1 = 4000; sqrt(Pr) = 2
    # Nu = 4000/(4.5 + 2*16.461475) = 4000/37.422951 = 106.886
    expected = 4000.0 / (4.5 + 2.0 * (0.155 * 10**1.62 + 10.0))
    assert turbulent_Gowen_Smith(Re=1e4, Pr=4.0, fd=0.08) == pytest.approx(
        expected, rel=RTOL
    )


def test_higher_reynolds():
    # Re*0.1 = 1e4; 1e4**0.54 = 10**2.16 = 144.54398; sqrt(Pr) = 3
    # Nu = 90000/(4.5 + 3*(22.404316 + 10)) = 90000/101.712949 = 884.843
    expected = 90000.0 / (4.5 + 3.0 * (0.155 * 10**2.16 + 10.0))
    assert turbulent_Gowen_Smith(Re=1e5, Pr=9.0, fd=0.08) == pytest.approx(
        expected, rel=RTOL
    )


def test_lower_prandtl_limit():
    # fd = 0.02: sqrt(fd/8) = 0.05, sqrt(8/fd) = 20; Re*0.05 = 1000
    # Re*Pr*0.05 = 700
    # Nu = 700/(4.5 + (6.461475 + 20)*0.836660) = 700/26.639278 = 26.277
    expected = 700.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 0.7**0.5)
    assert turbulent_Gowen_Smith(Re=2e4, Pr=0.7, fd=0.02) == pytest.approx(
        expected, rel=RTOL
    )


def test_upper_prandtl_limit():
    # Re*Pr*0.05 = 14300; sqrt(14.3) = 3.781534
    # Nu = 14300/(4.5 + 26.461475*3.781534) = 14300/104.56497 = 136.757
    expected = 14300.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 14.3**0.5)
    assert turbulent_Gowen_Smith(Re=2e4, Pr=14.3, fd=0.02) == pytest.approx(
        expected, rel=RTOL
    )


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 3.0, 14.3])
@pytest.mark.parametrize("fd", [0.02, 0.05, 0.1])
def test_matches_equation_over_grid(Re, Pr, fd):
    # Direct evaluation of the documented equation: s = sqrt(fd/8), 1/s = sqrt(8/fd)
    s = np.sqrt(fd / 8.0)
    bracket = 0.155 * np.power(Re * s, 0.54) + 1.0 / s
    expected = Re * Pr * s / (4.5 + bracket * np.sqrt(Pr))
    assert turbulent_Gowen_Smith(Re, Pr, fd) == pytest.approx(expected, rel=RTOL)


# LOOKS WRONG: the Notes give a range of 0.0021 ≤ eD ≤ 0.095, but neither the equation nor the signature has eD; I would expect a roughness input (e.g. in the 0.155(...)^0.54 term) or an explanation of how fd accounts for it, so check the equation against Gowen and Smith (1968).
# LOOKS WRONG: the example uses Re=1E5, but the stated range is 10^4 ≤ Re ≤ 5E4; I would expect an in-range example or a different upper limit, since the two do not agree.
