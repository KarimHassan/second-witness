import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def test_documented_example():
    # f/8 = 0.0023125, sqrt = 0.0480885; Re*sqrt = 4808.85
    # 0.155*4808.85**0.54 = 15.088; (8/f)**0.5 = 20.795
    # den = 4.5 + 35.883*1.095445 = 43.808; num = 5770.62; Nu = 131.725
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_unit_prandtl():
    # f/8 = 0.01, sqrt = 0.1; Re*sqrt = 1000; 1000**0.54 = 10**1.62
    # (8/f)**0.5 = 10; num = 1e4*1*0.1 = 1000
    expected = 1000.0 / (4.5 + (0.155 * 10**1.62 + 10.0) * 1.0)
    result = turbulent_Gowen_Smith(Re=1e4, Pr=1.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr, root_Pr", [(0.81, 0.9), (4.0, 2.0), (9.0, 3.0)])
def test_prandtl_dependence(Pr, root_Pr):
    # Re*(f/8)**0.5 = 1000; num = 1000*Pr
    # den = 4.5 + (0.155*10**1.62 + 10)*Pr**0.5
    expected = 1000.0 * Pr / (4.5 + (0.155 * 10**1.62 + 10.0) * root_Pr)
    result = turbulent_Gowen_Smith(Re=1e4, Pr=Pr, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-10)


def test_darcy_friction_factor_convention():
    # fd = 0.02: f/8 = 0.0025, sqrt = 0.05; (8/f)**0.5 = 20
    # Re*sqrt = 2e4*0.05 = 1000; num = 1000*4 = 4000; Pr**0.5 = 2
    expected = 4000.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 2.0)
    result = turbulent_Gowen_Smith(Re=2e4, Pr=4.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-10)


def test_reynolds_dependence():
    # f/8 = 0.01; Re*sqrt = 5e4*0.1 = 5000; num = 5000*2 = 10000
    # den = 4.5 + (0.155*5000**0.54 + 10)*2**0.5
    expected = 10000.0 / (4.5 + (0.155 * np.power(5000.0, 0.54) + 10.0) * np.sqrt(2.0))
    result = turbulent_Gowen_Smith(Re=5e4, Pr=2.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-10)


def test_positional_argument_order():
    # Order is (Re, Pr, fd); num = 1000*4 = 4000; Pr**0.5 = 2
    expected = 4000.0 / (4.5 + (0.155 * 10**1.62 + 10.0) * 2.0)
    result = turbulent_Gowen_Smith(1e4, 4.0, 0.08)
    assert result == pytest.approx(expected, rel=1e-10)


# LOOKS WRONG: the example uses Re=1E5, I would expect a value within the Notes range 10^4 ≤ Re ≤ 5E4, because the example as given is an extrapolation of the stated correlation.
