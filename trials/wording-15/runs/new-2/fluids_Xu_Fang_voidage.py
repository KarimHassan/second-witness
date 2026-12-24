import numpy as np
import pytest

from fluids.two_phase_voidage import Xu_Fang_voidage


def _expected(x, rhol, rhog, m, D, g=9.80665):
    # G = m/(pi D^2/4); Fr_lo = G^2/(g D rhol^2)
    # alpha_h = 1/(1 + (1-x)/x * rhog/rhol)
    # alpha = 1/(1 + (1 + 2 Fr_lo^-0.2 alpha_h^3.5) * (1-x)/x * rhog/rhol)
    G = m / (np.pi * D**2 / 4.0)
    Fr_lo = G**2 / (g * D * rhol**2)
    ratio = (1.0 - x) / x * rhog / rhol
    alpha_h = 1.0 / (1.0 + ratio)
    return 1.0 / (1.0 + (1.0 + 2.0 * Fr_lo**-0.2 * alpha_h**3.5) * ratio)


def test_documented_example():
    # G = 1/(pi*0.15^2) = 14.147; Fr_lo = (14.147/800)^2/(9.80665*0.3) = 1.063e-4
    # ratio = 1.5*0.003125 = 0.0046875; alpha_h = 0.995334
    # alpha = 1/(1 + (1 + 2*6.2330*0.98376)*0.0046875) = 0.941466
    result = Xu_Fang_voidage(0.4, 800.0, 2.5, m=1, D=0.3)
    assert result == pytest.approx(0.9414660089942093, rel=1e-9)


def test_moderate_froude_case():
    # Fr_lo = (1273.24/1000)^2/(9.80665*0.01) = 16.531
    # ratio = (0.7/0.3)*0.05 = 0.116667; alpha_h = 0.895522
    # alpha = 1/(1 + (1 + 2*0.570611*0.679624)*0.116667) = 0.828395
    result = Xu_Fang_voidage(0.3, 1000.0, 50.0, m=0.1, D=0.01)
    assert result == pytest.approx(0.828395, rel=1e-5)
    assert result == pytest.approx(_expected(0.3, 1000.0, 50.0, 0.1, 0.01), rel=1e-10)


def test_low_quality_case():
    # Fr_lo = (1018.59/1200)^2/(9.80665*0.005) = 14.694
    # ratio = 19*0.025 = 0.475; alpha_h = 0.677966
    # alpha = 1/(1 + (1 + 2*0.584215*0.256583)*0.475) = 0.618274
    result = Xu_Fang_voidage(0.05, 1200.0, 30.0, m=0.02, D=0.005)
    assert result == pytest.approx(0.618274, rel=1e-5)
    assert result == pytest.approx(_expected(0.05, 1200.0, 30.0, 0.02, 0.005), rel=1e-10)


def test_custom_gravity():
    # Fr_lo = 16.531*9.80665/1.62 = 100.07
    # alpha = 1/(1 + (1 + 2*0.398052*0.679624)*0.116667) = 0.847609
    result = Xu_Fang_voidage(0.3, 1000.0, 50.0, m=0.1, D=0.01, g=1.62)
    assert result == pytest.approx(0.847609, rel=1e-5)
    assert result == pytest.approx(_expected(0.3, 1000.0, 50.0, 0.1, 0.01, g=1.62), rel=1e-10)


@pytest.mark.parametrize("x", [0.001, 0.1, 0.5, 0.9, 0.999])
def test_equation_across_quality(x):
    # expected from the documented equation, evaluated step by step in _expected
    result = Xu_Fang_voidage(x, 950.0, 40.0, m=0.05, D=0.008)
    assert result == pytest.approx(_expected(x, 950.0, 40.0, 0.05, 0.008), rel=1e-10)


def test_all_gas_quality():
    # x = 1: (1-x)/x = 0, so alpha = 1/(1 + 0) = 1
    result = Xu_Fang_voidage(1.0, 1000.0, 50.0, m=0.1, D=0.01)
    assert result == pytest.approx(1.0, rel=1e-12)


def test_below_homogeneous_voidage():
    # alpha_h = 1/(1 + 0.116667) = 0.895522; the factor (1 + 2 Fr^-0.2 alpha_h^3.5) > 1
    result = Xu_Fang_voidage(0.3, 1000.0, 50.0, m=0.1, D=0.01)
    assert 0.0 < result < 0.895522


# LOOKS WRONG: the example (x=0.4, rhol=800, rhog=2.5, m=1, D=0.3) is shown as ordinary use, but I would expect inputs inside the stated limits, since it gives Frlo of about 1.1e-4 (minimum 0.02) and rhog/rhol of 0.0031 (minimum 0.004).
