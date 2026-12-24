import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def test_documented_example():
    # f/8 = 0.0023125, sqrt = 0.0480885, Re*sqrt = 4808.85
    # 0.155*4808.85**0.54 = 15.088, sqrt(8/f) = 20.795
    # den = 4.5 + (15.088 + 20.795)*1.095445 = 43.808
    # num = 1e5*1.2*0.0480885 = 5770.62, Nu = 131.72
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_unit_prandtl():
    # f/8 = 0.0025, sqrt = 0.05, Re*sqrt = 1000, sqrt(8/f) = 20
    # 1000**0.54 = 10**1.62
    # Nu = 2e4*1*0.05 / (4.5 + (0.155*10**1.62 + 20)*1), about 32.298
    expected = 1000.0 / (4.5 + (0.155 * 10**1.62 + 20.0))
    result = turbulent_Gowen_Smith(Re=2e4, Pr=1.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-12)


def test_prandtl_four():
    # Re*sqrt(f/8) = 1000, sqrt(8/f) = 20, Pr**0.5 = 2
    # Nu = 2e4*4*0.05 / (4.5 + (0.155*10**1.62 + 20)*2), about 69.659
    expected = 4000.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 2.0)
    result = turbulent_Gowen_Smith(Re=2e4, Pr=4.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-12)


def test_high_friction_factor():
    # f/8 = 0.01, sqrt = 0.1, Re*sqrt = 1000, sqrt(8/f) = 10, Pr**0.5 = 3
    # Nu = 1e4*9*0.1 / (4.5 + (0.155*10**1.62 + 10)*3)
    expected = 9000.0 / (4.5 + (0.155 * 10**1.62 + 10.0) * 3.0)
    result = turbulent_Gowen_Smith(Re=1e4, Pr=9.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-12)


def test_upper_reynolds_region():
    # f/8 = 0.0025, Re*sqrt(f/8) = 4e4*0.05 = 2000, sqrt(8/f) = 20
    # 2000**0.54 = 10**1.62 * 2**0.54, Pr**0.5 = 0.9
    # Nu = 4e4*0.81*0.05 / (4.5 + (0.155*10**1.62*2**0.54 + 20)*0.9)
    expected = 1620.0 / (4.5 + (0.155 * 10**1.62 * 2**0.54 + 20.0) * 0.9)
    result = turbulent_Gowen_Smith(Re=4e4, Pr=0.81, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Re", [1.5e4, 3e4, 4.5e4])
@pytest.mark.parametrize("Pr", [0.7, 5.0, 14.3])
@pytest.mark.parametrize("fd", [0.025, 0.05, 0.1])
def test_matches_documented_equation(Re, Pr, fd):
    # Nu = Re*Pr*sqrt(f/8) / (4.5 + (0.155*(Re*sqrt(f/8))**0.54 + sqrt(8/f))*sqrt(Pr))
    root = np.sqrt(fd / 8.0)
    expected = Re * Pr * root / (
        4.5 + (0.155 * np.power(Re * root, 0.54) + np.sqrt(8.0 / fd)) * np.sqrt(Pr)
    )
    result = turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd)
    assert result == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the Notes limit 0.0021 ≤ eD ≤ 0.095 but neither the equation nor the signature uses eD, I would expect the 0.155(...)^0.54 term to use the roughness Reynolds number eD*Re*(f/8)^0.5, because a rough-wall term normally scales with roughness height (check against Gowen and Smith, as this is from background knowledge).
# LOOKS WRONG: the example uses Re=1E5, I would expect a value within the stated 10^4 ≤ Re ≤ 5E4, because the example as given extrapolates to twice the upper limit.
