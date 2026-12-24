import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def test_documented_example():
    # sqrt(0.0185/8) = 0.0480885; u = 1e5*0.0480885 = 4808.85
    # 0.155*u**0.54 = 15.088; sqrt(8/0.0185) = 20.795
    # den = 4.5 + (15.088 + 20.795)*sqrt(1.2) = 43.808
    # Nu = 1e5*1.2*0.0480885/43.808 = 131.725
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_unit_prandtl():
    # f/8 = 0.01; u = 1e4*0.1 = 1000; u**0.54 = 10**1.62 = 41.686938
    # den = 4.5 + (0.155*41.686938 + 10)*1 = 20.961475
    # Nu = 1e4*1*0.1/20.961475 = 47.70656
    expected = 1000.0 / (4.5 + (0.155 * 10**1.62 + 10.0))
    result = turbulent_Gowen_Smith(Re=1e4, Pr=1.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-10)
    assert result == pytest.approx(47.70656, rel=1e-6)


def test_moderate_prandtl():
    # f/8 = 0.0025; u = 2e4*0.05 = 1000; sqrt(8/f) = 20
    # den = 4.5 + (6.461475 + 20)*2 = 57.42295
    # Nu = 2e4*4*0.05/57.42295 = 69.65856
    expected = 4000.0 / (4.5 + (0.155 * 10**1.62 + 20.0) * 2.0)
    result = turbulent_Gowen_Smith(Re=2e4, Pr=4.0, fd=0.02)
    assert result == pytest.approx(expected, rel=1e-10)
    assert result == pytest.approx(69.65856, rel=1e-6)


def test_high_re_and_prandtl():
    # f/8 = 0.01; u = 5e4*0.1 = 5000; u**0.54 = 99.413
    # den = 4.5 + (0.155*99.413 + 10)*3 = 80.727
    # Nu = 5e4*9*0.1/80.727 = 557.43
    expected = 45000.0 / (4.5 + (0.155 * np.power(5000.0, 0.54) + 10.0) * 3.0)
    result = turbulent_Gowen_Smith(Re=5e4, Pr=9.0, fd=0.08)
    assert result == pytest.approx(expected, rel=1e-10)
    assert result == pytest.approx(557.43, rel=1e-4)


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 3.0, 14.3])
@pytest.mark.parametrize("fd", [0.02, 0.04, 0.08])
def test_equation_over_stated_range(Re, Pr, fd):
    # Direct evaluation of the documented equation, with f the Darcy factor:
    # Nu = Re*Pr*sqrt(f/8) / (4.5 + (0.155*(Re*sqrt(f/8))**0.54 + sqrt(8/f))*sqrt(Pr))
    s = np.sqrt(fd / 8.0)
    expected = Re * Pr * s / (4.5 + (0.155 * (Re * s)**0.54 + 1.0 / s) * np.sqrt(Pr))
    assert turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd) == pytest.approx(expected, rel=1e-10)


# LOOKS WRONG: the Notes give a range 0.0021 ≤ eD ≤ 0.095, but neither the equation nor the signature includes eD; I would expect the roughness term to use e/D, likely as 0.155[(e/D) Re (f/8)^0.5]^0.54, because otherwise relative roughness enters only through fd.
# LOOKS WRONG: the example uses Re=1E5, but the stated range is 10^4 ≤ Re ≤ 5E4; an example inside the range would be expected, since this one presents an extrapolation as normal use.
