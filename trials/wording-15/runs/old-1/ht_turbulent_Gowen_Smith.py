import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def reference_nu(Re, Pr, fd):
    # Documented equation: Nu = Re Pr (f/8)^0.5 / (4.5 + [0.155 (Re (f/8)^0.5)^0.54 + (8/f)^0.5] Pr^0.5)
    s = np.sqrt(fd / 8.0)
    return Re * Pr * s / (4.5 + (0.155 * (Re * s) ** 0.54 + np.sqrt(8.0 / fd)) * np.sqrt(Pr))


def test_documented_example():
    # f/8 = 0.0023125, sqrt = 0.0480885; Re*sqrt = 4808.85; ^0.54 = 97.342; *0.155 = 15.088
    # + sqrt(8/f) = 20.795 -> 35.883; *sqrt(1.2) = 39.308; +4.5 = 43.808
    # Nu = 1e5*1.2*0.0480885/43.808 = 131.725
    assert turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185) == pytest.approx(131.72530453824106, rel=1e-10)


def test_unit_prandtl():
    # sqrt(0.02/8) = 0.05; Re*sqrt = 1000; 1000^0.54 = 10^1.62; sqrt(8/f) = 20
    # Nu = 20000*1*0.05 / (4.5 + (0.155*10^1.62 + 20)*1) = 1000/30.9615 = 32.298
    expected = 1000.0 / (4.5 + (0.155 * 10**1.62 + 20.0))
    assert turbulent_Gowen_Smith(Re=2e4, Pr=1.0, fd=0.02) == pytest.approx(expected, rel=1e-12)


def test_prandtl_four():
    # Same Re and f as above; sqrt(Pr) = 2
    # Nu = 20000*4*0.05 / (4.5 + (0.155*10^1.62 + 20)*2) = 4000/57.4230 = 69.66
    expected = 4000.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 2.0)
    assert turbulent_Gowen_Smith(Re=2e4, Pr=4.0, fd=0.02) == pytest.approx(expected, rel=1e-12)


def test_high_friction_factor():
    # sqrt(0.08/8) = 0.1; Re*sqrt = 1000; sqrt(8/f) = 10; sqrt(Pr) = 3
    # Nu = 1e4*9*0.1 / (4.5 + (0.155*10^1.62 + 10)*3) = 9000/53.884 = 167.02
    expected = 9000.0 / (4.5 + (0.155 * 10**1.62 + 10.0) * 3.0)
    assert turbulent_Gowen_Smith(Re=1e4, Pr=9.0, fd=0.08) == pytest.approx(expected, rel=1e-12)


def test_low_prandtl_upper_reynolds():
    # sqrt(f/8) = 0.05; Re*sqrt = 2500; 2500^0.54 = 68.374; *0.155 = 10.598; +20 = 30.598
    # *sqrt(0.7) = 25.600; +4.5 = 30.100; Nu = 50000*0.7*0.05/30.100 = 58.14
    expected = 1750.0 / (4.5 + (0.155 * 2500.0**0.54 + 20.0) * 0.7**0.5)
    assert turbulent_Gowen_Smith(Re=5e4, Pr=0.7, fd=0.02) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Re", [1.2e4, 2.5e4, 4.8e4])
@pytest.mark.parametrize("Pr", [0.8, 3.0, 14.0])
@pytest.mark.parametrize("fd", [0.025, 0.05, 0.09])
def test_matches_documented_equation_over_range(Re, Pr, fd):
    # Expected value is the documented equation evaluated directly in reference_nu
    assert turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd) == pytest.approx(reference_nu(Re, Pr, fd), rel=1e-12)


# LOOKS WRONG: the example uses Re=1E5, I would expect a value within the stated range 10^4 ≤ Re ≤ 5E4, because as written the example extrapolates to twice the upper limit.
